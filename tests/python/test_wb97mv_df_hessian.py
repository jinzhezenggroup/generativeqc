"""Fitted, not direct, WB97M-V Hessians against independent energy differences."""

import typing
from pathlib import Path

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, Primitive, Shell
from generativeqc import composite_rks_hessian as composite
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis
from generativeqc.profiles import canonical_hash
from generativeqc.response_solver import GMRESOptions
from generativeqc_compiler.integral.df_second_execute import DFSecondEvaluator


@pytest.fixture(autouse=True)
def explicit_exact_lr_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain independent second-order coverage for its qualified Hamiltonian."""
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")


@pytest.mark.parametrize("selector", (None, "auto", "df"))
@pytest.mark.parametrize("unrestricted", (False, True))
@pytest.mark.parametrize("endpoint", ("hvp", "hessian"))
def test_fitted_lr_second_order_rejects_exact_response_substitution(
    selector: str | None,
    unrestricted: bool,
    endpoint: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fitted first-order owner cannot borrow the existing exact-LR Hessian."""
    if selector is None:
        monkeypatch.delenv("GENERATIVEQC_DF_RANGE_EXCHANGE", raising=False)
    else:
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", selector)
    calculator = Calculator(
        method="wb97m-v-uks" if unrestricted else "wb97m-v",
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis=(
            Shell(0, 0, (Primitive(0.8, 1),)),
            Shell(1, 0, (Primitive(0.65, 1),)),
        ),
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
    )
    atoms = [("H", (0.13, -0.21, 0.17)), ("H", (0.43, 0.19, 2.1))]
    context = {"charge": int(unrestricted), "multiplicity": 2 if unrestricted else 1}
    try:
        with pytest.raises(NotImplementedError, match="does not support fitted LR"):
            if endpoint == "hvp":
                calculator.hessian_vector_product(
                    atoms,
                    np.array([[0, 0, 0.1], [0, 0, -0.1]]),
                    **context,
                    cache=tmp_path,
                )
            else:
                calculator.hessian(atoms, **context, cache=tmp_path)
    finally:
        calculator.clear_cache()


@pytest.mark.parametrize(
    "family,angular",
    (
        ("coulomb_metric", (1, 0)),
        ("coulomb_metric", (3, 2)),
        ("three_center_eri", (1, 0, 0)),
        ("three_center_eri", (2, 1, 1)),
        ("three_center_eri", (0, 0, 3)),
    ),
)
def test_physical_df_primitive_gradient_jvp(
    family: str, angular: tuple, tmp_path: Path
) -> None:
    count = len(angular)
    evaluator = DFSecondEvaluator(family, angular, (0, 1, 2), tmp_path)
    centers = np.array(((0.1, -0.2, 0.3), (0.3, 0.2, 1.1), (-0.4, 0.5, 0.8)))[:count]
    direction = np.array(
        ((0.1, -0.03, 0.07), (-0.02, 0.06, -0.04), (0.03, 0.02, 0.01))
    )[:count]
    primitives = tuple(((0.7 + 0.2 * index, 1.0),) for index in range(count))
    values = evaluator.contract(primitives, centers, direction)
    step = 1e-4
    plus = evaluator.contract(primitives, centers + step * direction, direction)
    minus = evaluator.contract(primitives, centers - step * direction, direction)
    np.testing.assert_allclose(
        values[:, 1 + 3 * count :],
        (plus[:, 1 : 1 + 3 * count] - minus[:, 1 : 1 + 3 * count]) / (2 * step),
        atol=3e-9,
        rtol=3e-8,
    )
    np.testing.assert_allclose(
        np.einsum("pc,c->p", values[:, 1 : 1 + 3 * count], direction.reshape(-1)),
        (plus[:, 0] - minus[:, 0]) / (2 * step),
        atol=3e-9,
        rtol=3e-8,
    )


@pytest.mark.parametrize("unrestricted", (False, True))
def test_fitted_hvp_matches_reconverged_energy(
    unrestricted: bool, tmp_path: Path
) -> None:
    atoms = [("H", (0.13, -0.21, 0.17)), ("H", (0.43, 0.19, 2.1))]
    direction = np.array([[0.02, -0.03, 0.1], [-0.02, 0.03, -0.1]])
    left = np.array([[0.03, 0.04, -0.07], [-0.03, -0.04, 0.07]])
    calculator = Calculator(
        method="wb97m-v-uks" if unrestricted else "wb97m-v",
        device="cpu",
        basis_representation="spherical",
        density_fitting="cpu",
        auxiliary_basis=(
            Shell(0, 0, (Primitive(0.8, 1),)),
            Shell(1, 0, (Primitive(0.65, 1),)),
        ),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
        ks_options=KsOptions(
            grid=GridSpec(radial_points=8, angular_polar=4, angular_azimuth=8)
        ),
    )
    context = {"charge": int(unrestricted), "multiplicity": 2 if unrestricted else 1}
    result = calculator.hessian_vector_product(
        atoms,
        direction,
        **context,
        cache=tmp_path,
        solver_options=GMRESOptions(atol=1e-12, rtol=1e-11),
    )
    assert (
        result.diagnostics["density_fitting"] == "full-rank-full-range-jk-plus-exact-lr"
    )
    assert result.diagnostics["response_residual_norm"] < 2e-10
    np.testing.assert_allclose(result.value.sum(axis=0), 0, atol=2e-8)
    errors = []
    for step in (3e-3, 1e-3):
        finite = 0.0
        for first in (-1, 1):
            for second in (-1, 1):
                displaced = [
                    (
                        element,
                        np.asarray(position)
                        + step * (first * lmotion + second * rmotion),
                    )
                    for (element, position), lmotion, rmotion in zip(
                        atoms, left, direction, strict=True
                    )
                ]
                energy = calculator.singlepoint(
                    displaced, **context, properties=("energy",)
                )
                assert energy.converged
                finite += first * second * energy.energy / (4 * step**2)
        errors.append(abs(np.sum(result.value * left) - finite))
    assert max(errors) < 3e-6
    if not unrestricted:
        matrix = calculator.hessian(atoms, **context, cache=tmp_path)
        assert matrix.diagnostics["posthoc_symmetrization"] is False
        assert matrix.diagnostics["raw_symmetry_error"] < 2e-7
        np.testing.assert_allclose(
            matrix.matrix @ direction.reshape(-1), result.value.reshape(-1), atol=3e-9
        )


@pytest.mark.parametrize("unrestricted", (False, True))
def test_rank_truncated_fitting_metric_fails_without_direct_fallback(
    unrestricted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plans, auxiliaries = [], []

    class AdmissionPlan(composite.FockPlan):
        def __init__(
            self, basis: typing.Any, spec: typing.Any, **options: typing.Any
        ) -> None:
            assert spec.coulomb.present
            assert spec.coulomb.approximation == "density_fitted"
            super().__init__(basis, spec, **options)
            plans.append(self)
            auxiliaries.append(options["auxiliary"])

        def evaluate(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            raise AssertionError("rank-truncated Hessian reached Fock evaluation")

    monkeypatch.setattr(composite, "FockPlan", AdmissionPlan)
    duplicate = Shell(0, 0, (Primitive(0.8, 1),))
    calculator = Calculator(
        method="wb97m-v-uks" if unrestricted else "wb97m-v",
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis=(duplicate, duplicate),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
        ks_options=KsOptions(
            grid=GridSpec(radial_points=8, angular_polar=4, angular_azimuth=8)
        ),
    )
    atoms = [("H", (0.1, -0.2, 0.3)), ("H", (0.3, 0.2, 1.8))]
    with pytest.raises(NotImplementedError, match="full-rank metric"):
        calculator.hessian_vector_product(
            atoms,
            np.array([[0, 0, 0.1], [0, 0, -0.1]]),
            charge=int(unrestricted),
            multiplicity=2 if unrestricted else 1,
            cache=tmp_path,
        )
    assert plans
    for plan in plans:
        with pytest.raises(RuntimeError, match="closed"):
            _ = plan.diagnostics
    for auxiliary in auxiliaries:
        with pytest.raises(RuntimeError, match="closed"):
            auxiliary.evaluate(np.zeros((1, 3)))


@pytest.mark.parametrize("unrestricted", (False, True))
def test_full_rank_fitting_preserves_fock_provenance_rejection(
    unrestricted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    apply = composite._CompositeJK.coulomb_exchange

    def mismatched_interaction(self: typing.Any, density: np.ndarray) -> tuple:
        interaction, exchange = apply(self, density)
        return interaction + 1e-4, exchange

    def forbidden_response(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        raise AssertionError("inconsistent Fock reached response execution")

    monkeypatch.setattr(
        composite._CompositeJK, "coulomb_exchange", mismatched_interaction
    )
    monkeypatch.setattr(composite, "solve", forbidden_response)
    monkeypatch.setattr(
        composite.CompositeUKSResponse, "solve_nuclear", forbidden_response
    )
    calculator = Calculator(
        method="wb97m-v-uks" if unrestricted else "wb97m-v",
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis=(
            Shell(0, 0, (Primitive(0.8, 1),)),
            Shell(1, 0, (Primitive(0.65, 1),)),
        ),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
        ks_options=KsOptions(
            grid=GridSpec(radial_points=8, angular_polar=4, angular_azimuth=8)
        ),
    )
    atoms = [("H", (0.1, -0.2, 0.3)), ("H", (0.3, 0.2, 1.8))]
    with pytest.raises(
        ValueError, match="compiler AD/native SCF Fock provenance mismatch"
    ):
        calculator.hessian_vector_product(
            atoms,
            np.array([[0, 0, 0.1], [0, 0, -0.1]]),
            charge=int(unrestricted),
            multiplicity=2 if unrestricted else 1,
            cache=tmp_path,
        )


@pytest.mark.parametrize("representation", ("cartesian", "spherical"))
def test_explicit_auxiliary_record_keeps_its_own_representation(
    representation: str, tmp_path: Path
) -> None:
    auxiliary = BasisSet(
        "Cartesian fitting fixture",
        (
            ElementBasis(
                1,
                (
                    BasisShell(0, ("0.8",), (("1",),)),
                    BasisShell(2, ("0.6",), (("1",),)),
                ),
            ),
        ),
        BasisProvenance(
            "synthetic test",
            "1",
            "mathematical fixture",
            canonical_hash({"s": 0.8, "d": 0.6}),
        ),
        representation=representation,
    )
    calculator = Calculator(
        method="wb97m-v",
        device="cpu",
        density_fitting="cpu",
        basis_representation="spherical",
        auxiliary_basis=auxiliary,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
        ks_options=KsOptions(
            grid=GridSpec(radial_points=8, angular_polar=4, angular_azimuth=8)
        ),
    )
    atoms = [("H", (0.1, -0.2, 0.3)), ("H", (0.3, 0.2, 1.8))]
    direction = np.array([[0.02, -0.03, 0.1], [-0.02, 0.03, -0.1]])
    left = np.array([[0.03, 0.04, -0.07], [-0.03, -0.04, 0.07]])
    result = calculator.hessian_vector_product(atoms, direction, cache=tmp_path)
    step = 1e-3
    finite = 0.0
    for first in (-1, 1):
        for second in (-1, 1):
            displaced = [
                (
                    element,
                    np.asarray(position) + step * (first * lmotion + second * rmotion),
                )
                for (element, position), lmotion, rmotion in zip(
                    atoms, left, direction, strict=True
                )
            ]
            finite += (
                first
                * second
                * calculator.singlepoint(displaced, properties=("energy",)).energy
                / (4 * step**2)
            )
    np.testing.assert_allclose(
        np.sum(result.value * left), finite, atol=3e-6, rtol=3e-5
    )


@pytest.mark.parametrize("spins", (1, 2))
def test_cuda_composite_response_fitted_jk_uses_df_fock_program(spins: int) -> None:
    """Density-fitted CudaCompositeResponse.jk must invoke df.fock_program."""
    from fractions import Fraction
    from types import SimpleNamespace

    from generativeqc.cuda_composite_hessian import CudaCompositeResponse
    from generativeqc_compiler.method.stationary_df_second import df_second_programs

    rng = np.random.default_rng(42 + spins)
    nao, naux = 3, 4
    short_exchange = Fraction(15, 100)
    long_exchange = Fraction(1, 1)
    _, _, _, fock_program = df_second_programs(nao, naux, spins, short_exchange)

    raw_d = rng.normal(size=(spins, nao, nao))
    density = 0.5 * (raw_d + np.swapaxes(raw_d, -1, -2))
    raw_b = rng.normal(size=(nao, nao, naux))
    three_center = 0.5 * (raw_b + np.swapaxes(raw_b, 0, 1))
    metric_factor = rng.normal(size=(naux, naux))
    metric = metric_factor @ metric_factor.T + np.eye(naux)
    inverse = np.linalg.inv(metric)
    raw_lr = rng.normal(size=(nao, nao, nao, nao))
    eri_long = 0.125 * (
        raw_lr
        + raw_lr.transpose(1, 0, 2, 3)
        + raw_lr.transpose(0, 1, 3, 2)
        + raw_lr.transpose(1, 0, 3, 2)
        + raw_lr.transpose(2, 3, 0, 1)
        + raw_lr.transpose(3, 2, 0, 1)
        + raw_lr.transpose(2, 3, 1, 0)
        + raw_lr.transpose(3, 2, 1, 0)
    )

    owner = CudaCompositeResponse.__new__(CudaCompositeResponse)
    owner.execution = SimpleNamespace(cp=np)
    owner.transform = None
    owner.fitted = True
    owner.resident_eri = True
    owner.eri_long = eri_long
    owner.short_exchange = float(short_exchange)
    owner.long_exchange = float(long_exchange)
    owner.df = SimpleNamespace(
        fock_program=fock_program,
        three_center=three_center,
        inverse=inverse,
        ad_budget_bytes=16 << 20,
    )

    actual = owner.jk(density)

    # Independent reference: fitted full-range J - a_SR/occ * K_DF - (a_LR - a_SR)/occ * K_LR
    occupation = 1 if spins == 2 else 2
    eri_df = np.einsum("ijp,pq,klq->ijkl", three_center, inverse, three_center)
    j_df = np.einsum("ijkl,kl->ij", eri_df, density.sum(axis=0))
    k_df = np.einsum("ikjl,skl->sij", eri_df, density)
    k_lr = np.einsum("ikjl,skl->sij", eri_long, density)
    expected = (
        j_df[None]
        - (float(short_exchange) / occupation) * k_df
        - ((float(long_exchange) - float(short_exchange)) / occupation) * k_lr
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("spins", (1, 2))
def test_cuda_composite_response_fitted_apply_streams_long_range_eri_once(
    spins: int,
) -> None:
    """DF-RSH _apply must stream exact long-range ERI second derivatives once."""
    from types import SimpleNamespace

    from generativeqc.cuda_composite_hessian import CudaCompositeResponse

    rng = np.random.default_rng(100 + spins)
    natom = 2
    nao = 2
    vector = rng.normal(size=(natom, 3))
    density = rng.normal(size=(spins, nao, nao))
    density_deriv = rng.normal(size=(spins, nao, nao))
    weighted_density = rng.normal(size=(spins, nao, nao))
    weighted_deriv = rng.normal(size=(spins, nao, nao))
    coords = (
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 0, 1]),
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 0, 1]),
    )
    lr_basis_kernel = rng.normal(size=(len(coords[0]), natom, 3))
    short_exchange = 0.15
    long_exchange = 1.0
    fitted_coulomb = rng.normal(size=(natom, 3))
    fitted_exchange = rng.normal(size=(natom, 3))
    grid_xc = rng.normal(size=(natom, 3))

    eri_calls: list[tuple[str | None, float]] = []

    class FakeSources:
        def contract(
            self,
            family: str,
            vec: np.ndarray,
            weights_or_fn: object,
            moving: object = None,
            *,
            radial: str | None = None,
            omega: float = 0.0,
        ) -> np.ndarray:
            del vec, moving
            if family == "eri":
                eri_calls.append((radial, omega))
                assert callable(weights_or_fn)
                w0, w1 = weights_or_fn(coords)
                return np.einsum("t,tac->ac", w0 + 0.5 * w1, lr_basis_kernel)
            return np.zeros((natom, 3))

    owner = CudaCompositeResponse.__new__(CudaCompositeResponse)
    owner.execution = SimpleNamespace(cp=np, check=lambda: None)
    owner.transform = None
    owner.fitted = True
    owner.short_exchange = short_exchange
    owner.long_exchange = long_exchange
    owner.omega = 0.3
    owner.ecp = None
    owner.device_state = SimpleNamespace(
        density=density, weighted_density=weighted_density
    )
    owner.topology = SimpleNamespace(
        nbf=nao,
        atoms=(
            SimpleNamespace(position=(0.0, 0.0, 0.0), atomic_number=1),
            SimpleNamespace(position=(0.0, 0.0, 1.4), atomic_number=1),
        ),
    )
    owner.plan = SimpleNamespace(
        source_names=(
            "xc",
            "one_electron",
            "overlap_pulay",
            "coulomb",
            "exchange_short_range",
            "exchange_long_range",
            "nuclear",
        )
    )
    owner.sources = FakeSources()
    owner.grid = SimpleNamespace(hvp=lambda v, dd: {"xc": grid_xc.copy()})
    owner.df = SimpleNamespace(
        hvp=lambda v, dd: {
            "coulomb": fitted_coulomb.copy(),
            "exchange": fitted_exchange.copy(),
        }
    )
    owner.frozen = lambda v: (None, None)
    fake_response = SimpleNamespace(
        density_derivative=density_deriv,
        energy_weighted_density_derivative=weighted_deriv,
    )
    owner.response = SimpleNamespace(solve=lambda *args: fake_response)

    def fake_weights(source: str, resp: object, coordinates: object = None) -> tuple:
        del resp
        if source in ("one_electron", "overlap_pulay"):
            return np.zeros((nao, nao)), np.zeros((nao, nao))
        assert coordinates is not None
        first, second, third, fourth = coordinates
        # Exchange weight is strictly proportional to its range exchange coefficient.
        coeff = short_exchange if source == "exchange_short_range" else long_exchange
        w0 = coeff * np.sum(
            density[:, first, third] * density[:, second, fourth], axis=0
        )
        w1 = coeff * np.sum(
            density_deriv[:, first, third] * density[:, second, fourth]
            + density[:, first, third] * density_deriv[:, second, fourth],
            axis=0,
        )
        return w0, w1

    owner.weights = fake_weights  # type: ignore[method-assign]

    total, components, _ = owner._apply(vector, options=None)  # type: ignore[arg-type]

    assert eri_calls == [("long_range", 0.3)]
    w0_sr, w1_sr = fake_weights("exchange_short_range", fake_response, coords)
    w0_lr, w1_lr = fake_weights("exchange_long_range", fake_response, coords)
    expected_lr = np.einsum("t,tac->ac", w0_lr + 0.5 * w1_lr, lr_basis_kernel)
    expected_sr = fitted_exchange - np.einsum(
        "t,tac->ac", w0_sr + 0.5 * w1_sr, lr_basis_kernel
    )
    np.testing.assert_allclose(
        components["exchange_long_range"], expected_lr, atol=1e-13, rtol=1e-13
    )
    np.testing.assert_allclose(
        components["exchange_short_range"], expected_sr, atol=1e-13, rtol=1e-13
    )
    np.testing.assert_allclose(total, sum(components.values()), atol=1e-13, rtol=1e-13)
