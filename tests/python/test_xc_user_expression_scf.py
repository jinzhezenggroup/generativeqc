"""Molecular acceptance for explicitly compiled semilocal functionals."""

import ctypes
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from shutil import copyfile, which
from time import perf_counter
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    BasisProvenance,
    BasisSet,
    BasisShell,
    Calculator,
    ElementBasis,
    _native,
)
from generativeqc._basis_builtin import resolve_record
from generativeqc._dft_gradient import StationaryKsState
from generativeqc.automatic_artifacts import read_automatic_artifact_diagnostic
from generativeqc.extensions import xc
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.dft import NativeAO
from generativeqc_compiler.method.ks_execution import compile_ks_execution_plan

FORMULA = "-rho_a*rho_b/70 - (rho_a**2 + rho_b**2)/110"
SIGMA = " + (sigma_aa + sigma_bb)/300 + sigma_ab*(rho_a + rho_b)/500"
TAU = " + tau_a/200 + tau_b/180 + (rho_a*tau_a + rho_b*tau_b)/1000"
# Spin scaling of the Dirac/Slater exchange energy per volume, in atomic units.
SLATER = "-0.9305257363491002*(xp.pow(rho_a, 4/3) + rho_b**(4/3))"
# Keep the test source differentiable at a completely empty spin. The explicit
# shift changes exchange only in the extreme tail; no runtime clips the inputs.
PBE_FACTOR = 0.2195149727645171 / (0.804 * 4 * (6 * np.pi**2) ** (2 / 3))
PBE_EXCHANGE = " + ".join(
    f"-0.9305257363491002*rho_{spin}**(4/3)"
    f"*(1.804-0.804/(1+{PBE_FACTOR}*sigma_{spin * 2}/(1e-24+rho_{spin})**(8/3)))"
    for spin in ("a", "b")
)
CASES = [
    pytest.param("unpolarized", ("He", "H"), 1, 1, ((0.3, 0.2, 1.8),), id="heh+"),
    pytest.param("polarized", ("Li", "H"), 1, 2, ((0.3, 0.2, 2.7),), id="lih+"),
    pytest.param("polarized", ("H", "H"), 1, 2, ((0.2, 0.1, 1.5),), id="h2+"),
    pytest.param("unpolarized", ("H", "H"), 0, 1, ((0.2, 0.1, 1.5),), id="h2"),
    pytest.param(
        "unpolarized",
        ("O", "H", "H"),
        0,
        1,
        ((1.5, -0.15, 1.05), (-1.31, -0.13, 1.08)),
        id="water",
    ),
]
DF_CASES = [
    pytest.param(
        "unpolarized",
        ("H", "H"),
        0,
        1,
        ((0.2, 0.1, 1.5),),
        "cpu",
        "cartesian",
        id="h2-df-j",
    ),
    pytest.param(
        "unpolarized",
        ("O", "H", "H"),
        0,
        1,
        ((1.5, -0.15, 1.05), (-1.31, -0.13, 1.08)),
        "cpu",
        "cartesian",
        id="water-df-j",
    ),
    pytest.param(
        "polarized",
        ("H", "H"),
        1,
        2,
        ((0.2, 0.1, 1.5),),
        "cpu",
        "cartesian",
        id="h2+-df-j",
    ),
    pytest.param(
        "polarized",
        ("Li", "H"),
        1,
        2,
        ((0.3, 0.2, 2.7),),
        "cpu",
        "cartesian",
        id="lih+-df-j",
    ),
    pytest.param(
        "unpolarized",
        ("O", "H", "H"),
        0,
        1,
        ((1.5, -0.15, 1.05), (-1.31, -0.13, 1.08)),
        "cpu",
        "spherical",
        id="water-sph-df-j",
    ),
]
GEOMETRY_SHIFT = np.array(
    [(0.014, 0.021, -0.012), (-0.031, 0.034, 0.03), (0.041, -0.019, 0.028)]
)


@pytest.fixture(scope="module")
def compile_method(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., xc.CompiledExpressionMethod]:
    host_compiler = os.environ.get("CXX") or "c++"
    executable = which(host_compiler)
    if executable is None:
        if os.environ.get("GENERATIVEQC_TEST_USER_XC_NVCC"):
            pytest.fail(
                f"CUDA user-XC qualification needs host compiler {host_compiler!r}"
            )
        pytest.skip("requires a runtime C++ compiler")
    compiler = CppCompilerAdapter(executable)
    cache = tmp_path_factory.mktemp("compiled-user-xc")

    def build(
        *,
        spin: str = "unpolarized",
        formula: str = FORMULA,
        ingredients: tuple[str, ...] = ("rho",),
        cuda_compiler: CudaCompilerAdapter | None = None,
        language: str = "polynomial",
        response_order: int = 1,
    ) -> xc.CompiledExpressionMethod:
        return xc.compile_expression_method(
            xc.expression(formula, ingredients=ingredients, language=language),
            compiler=compiler,
            cache=cache,
            spin=spin,
            cuda_compiler=cuda_compiler,
            response_order=response_order,
        )

    return build


def test_compiled_lda_response_leaf(compile_method: Callable) -> None:
    """Compare the native ABI with hand derivatives at vacuum and spin boundaries."""
    formula = "rho_a**3/4 - rho_a*rho_b/3 + rho_b**2/7"
    first_order = compile_method(formula=formula)
    second_order = compile_method(formula=formula, response_order=2)
    assert first_order.method_ir.identity == second_order.method_ir.identity
    assert first_order._binary_sha256 != second_order._binary_sha256
    library = ctypes.CDLL(str(second_order._path))
    evaluate = library.xc_user_expression_lda_response_v1
    evaluate.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2
    evaluate.restype = ctypes.c_bool
    for alpha, beta in [(0.0, 0.0), (0.7, 0.0), (0.0, 0.8), (0.3, 0.9)]:
        rho = (ctypes.c_double * 2)(alpha, beta)
        values = (ctypes.c_double * 6)()
        assert evaluate(rho, values)
        np.testing.assert_allclose(
            values[:],
            [
                alpha**3 / 4 - alpha * beta / 3 + beta**2 / 7,
                3 * alpha**2 / 4 - beta / 3,
                -alpha / 3 + 2 * beta / 7,
                1.5 * alpha,
                -1 / 3,
                2 / 7,
            ],
            atol=1e-15,
            rtol=0.0,
        )
    sentinel = (ctypes.c_double * 6)(*[8.0] * 6)
    for invalid in [-1.0, np.nan, np.inf, 1e300]:
        assert not evaluate((ctypes.c_double * 2)(invalid, 0.0), sentinel)
        assert sentinel[:] == [8.0] * 6


def test_molecular_lda_response_refuses_unqualified_input(
    compile_method: Callable,
) -> None:
    with pytest.raises(ValueError, match="smooth bounded LDA polynomial"):
        compile_method(formula=SLATER, language="semilocal", response_order=2)
    with pytest.raises(ValueError, match="order-two LDA"):
        compile_method(
            formula=FORMULA + SIGMA, ingredients=("rho", "sigma"), response_order=2
        )
    with pytest.raises(ValueError, match="CPU RKS"):
        compile_method(spin="polarized", response_order=2)


@pytest.mark.parametrize("moved", [False, True])
def test_user_lda_analytic_hvp_and_hessian(
    compile_method: Callable, moved: bool
) -> None:
    """Compare analytic native columns with independently reconverged forces."""
    from generativeqc._native_cpu_hessian import (
        compiled_expression_available,
        execute_batch,
    )

    if not compiled_expression_available(_native.load_library()):
        pytest.skip("requires the native host expression Hessian owner")
    formula = f"({FORMULA}) + (rho_a**3 + rho_b**3)/900"
    second_order = compile_method(formula=formula, response_order=2)
    first_order = compile_method(formula=formula)
    basis = resolve_record(_native.load_library(), "sto-3g", "cartesian")
    calculator = Calculator(method=second_order, basis=basis, density_tolerance=1e-10)
    force_only = Calculator(method=first_order, basis=basis, density_tolerance=1e-10)
    elements = ("He", "H")
    geometry = np.array([(0.12, -0.19, 0.04), (0.31, 0.18, 1.78)])
    if moved:
        geometry += 4 * GEOMETRY_SHIFT[: len(elements)]
    direction = np.array([[0.28, -0.31, 0.13], [0.17, 0.09, -0.52]])

    def atoms(positions: np.ndarray) -> list:
        return list(zip(elements, positions, strict=True))

    def forces(positions: np.ndarray) -> np.ndarray:
        with force_only.prepare_batch(
            [atoms(positions)], charges=[1], warm_start=False
        ) as batch:
            item = batch.execute(properties=("energy", "forces"), strict=True).items[0]
            assert item.converged
            return item.forces

    step = 2e-4
    numeric = (
        forces(geometry - step * direction) - forces(geometry + step * direction)
    ) / (2 * step)
    hvp = calculator.hessian_vector_product(atoms(geometry), direction, charge=1)
    np.testing.assert_allclose(hvp.value, numeric, atol=2e-6, rtol=0)
    assert hvp.diagnostics["response_residual_norm"] < 2e-10
    assert hvp.diagnostics["response_xc_point_visits"] > 0
    assert hvp.diagnostics["assembly_scope"] == "complete-native-response"

    if moved:
        initial = geometry - 4 * GEOMETRY_SHIFT[: len(elements)]
        with calculator.prepare_batch(
            [atoms(initial)], charges=[1], warm_start=False
        ) as batch:
            batch.execute(properties=("energy",), strict=True)
            batch.execute([geometry], properties=("energy",), strict=True)
            replay = execute_batch(
                calculator,
                batch,
                calculator._checked_rks_second_order_atoms(
                    atoms(geometry), multiplicity=1, endpoint="hvp"
                ),
                charge=1,
                multiplicity=1,
                direction=direction,
            )
            np.testing.assert_allclose(replay.value, hvp.value, atol=2e-10, rtol=0)

    matrix = calculator.hessian(atoms(geometry), charge=1).matrix
    np.testing.assert_allclose(matrix, matrix.T, atol=2e-9, rtol=0)
    np.testing.assert_allclose(
        matrix @ direction.ravel(), hvp.value.ravel(), atol=2e-10, rtol=0
    )
    np.testing.assert_allclose(
        matrix @ np.tile(np.eye(3), (len(elements), 1)), 0, atol=2e-8, rtol=0
    )
    with pytest.raises(NotImplementedError, match="does not expose public hvp"):
        force_only.hessian_vector_product(atoms(geometry), direction, charge=1)


def _independent_reference(
    molecule: Any,
    state: StationaryKsState,
    scale: float,
    *,
    ingredients: tuple[str, ...],
    auxiliary_basis: dict | None = None,
) -> tuple[Callable[..., tuple[float, np.ndarray, float]], np.ndarray]:
    """Use libcint, NumPy quadrature and hand derivatives rather than XC codegen."""
    from pyscf import df, dft, scf

    restricted = state.identity.spin == "unpolarized"
    ao, *jets = dft.numint.eval_ao(molecule, state.grid.points, deriv=1)
    jets = np.array(jets)
    weights = state.grid.weights
    overlap = molecule.intor("int1e_ovlp")
    hcore = scf.hf.get_hcore(molecule)
    if auxiliary_basis is None:
        eri = molecule.intor("int2e")
    else:
        suffix = "cart" if molecule.cart else "sph"
        auxiliary = df.addons.make_auxmol(molecule, auxiliary_basis)
        metric = auxiliary.intor(f"int2c2e_{suffix}")
        three_center = df.incore.aux_e2(molecule, auxiliary, intor=f"int3c2e_{suffix}")
        values, vectors = np.linalg.eigh(metric)
        selected = values > 1e-10 * values[-1]
        inverse = (vectors[:, selected] / values[selected]) @ vectors[:, selected].T
        eri = np.einsum("ijA,AB,klB->ijkl", three_center, inverse, three_center)

    def evaluate(density: np.ndarray) -> tuple[float, np.ndarray, float]:
        total = density[0] if restricted else density.sum(axis=0)
        spin_density = np.repeat(0.5 * density, 2, axis=0) if restricted else density
        alpha, beta = np.einsum("pi,sij,pj->sp", ao, spin_density, ao)
        exc_density = -alpha * beta / 70 - (alpha**2 + beta**2) / 110
        vrho = np.array([-beta / 70 - alpha / 55, -alpha / 70 - beta / 55])
        gradient_potential = 0.0
        kinetic_potential = 0.0
        if "sigma" in ingredients:
            grad_a, grad_b = 2 * np.einsum("cpi,sij,pj->scp", jets, spin_density, ao)
            sigma_ab = np.einsum("cp,cp->p", grad_a, grad_b)
            exc_density += (
                np.sum(grad_a**2 + grad_b**2, axis=0) / 300
                + sigma_ab * (alpha + beta) / 500
            )
            vrho += sigma_ab / 500
            grad_v = np.array(
                [
                    grad_a / 150 + grad_b * (alpha + beta) / 500,
                    grad_b / 150 + grad_a * (alpha + beta) / 500,
                ]
            )
            half = np.einsum("p,scp,cpi,pj->sij", weights, grad_v, jets, ao)
            gradient_potential = half + half.swapaxes(-1, -2)
        if "tau" in ingredients:
            tau_a, tau_b = 0.5 * np.einsum("cpi,sij,cpj->sp", jets, spin_density, jets)
            exc_density += (
                tau_a / 200 + tau_b / 180 + (alpha * tau_a + beta * tau_b) / 1000
            )
            vrho += np.array([tau_a, tau_b]) / 1000
            vtau = [1 / 200 + alpha / 1000, 1 / 180 + beta / 1000]
            kinetic_potential = 0.5 * np.einsum(
                "p,sp,cpi,cpj->sij", weights, vtau, jets, jets
            )
        potential = (
            np.einsum(
                "p,sp,pi,pj->sij",
                weights,
                vrho,
                ao,
                ao,
            )
            + gradient_potential
            + kinetic_potential
        )
        exc = scale * (weights @ exc_density)
        potential *= scale
        coulomb = np.einsum("ijkl,kl->ij", eri, total)
        potential = potential.mean(axis=0, keepdims=True) if restricted else potential
        energy = molecule.energy_nuc() + np.sum(total * (hcore + 0.5 * coulomb)) + exc
        return energy, hcore + coulomb + potential, exc

    return evaluate, overlap


def _libcint_basis(basis: Any, elements: tuple[str, ...]) -> dict:
    """Reuse the contracted basis parameters, not the native AO evaluator."""
    from pyscf import gto

    return {
        symbol: [
            [
                shell.angular_momentum,
                *[
                    list(map(float, row))
                    for row in zip(shell.exponents, *shell.coefficients, strict=True)
                ],
            ]
            for shell in next(
                element.shells
                for element in basis.elements
                if element.atomic_number == gto.charge(symbol)
            )
        ]
        for symbol in elements
    }


@pytest.mark.parametrize(
    "spin,elements,charge,multiplicity,position,density_fitting,representation",
    [pytest.param(*case.values, "none", "cartesian", id=case.id) for case in CASES]
    + DF_CASES,
)
@pytest.mark.parametrize(
    "ingredients,formula",
    [
        (("rho",), FORMULA),
        (("rho", "sigma"), FORMULA + SIGMA),
        (("rho", "sigma", "tau"), FORMULA + SIGMA + TAU),
    ],
    ids=("lda", "gga", "meta_gga"),
)
def test_native_user_xc_stationary_molecular_energy_and_forces(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
    spin: str,
    elements: tuple[str, ...],
    charge: int,
    multiplicity: int,
    position: tuple[tuple[float, ...], ...],
    density_fitting: str,
    representation: str,
    ingredients: tuple[str, ...],
    formula: str,
) -> None:
    pyscf = pytest.importorskip("pyscf")
    monkeypatch.setenv("GENERATIVEQC_PROFILE", "off")
    # Keep the illustrative high-degree sigma terms perturbative at oxygen's core.
    scale = 0.01 if "O" in elements else 1.0
    model = compile_method(
        spin=spin, formula=f"({formula})*{scale}", ingredients=ingredients
    )
    basis = resolve_record(_native.load_library(), "sto-3g", representation)
    auxiliary = basis if density_fitting == "cpu" else None
    calculator = Calculator(
        method=model,
        basis=basis,
        density_tolerance=1e-8,
        density_fitting=density_fitting,
        auxiliary_basis=auxiliary,
    )
    reference_basis = _libcint_basis(basis, elements)
    assert calculator.method_ir == model.method_ir
    assert compile_ks_execution_plan(calculator.method_ir).required_lowerers == (
        "user-expression-xc",
    )
    coordinates = np.array([(0.1, -0.2, 0.0), *position])
    moved = coordinates + GEOMETRY_SHIFT[: len(elements)]
    atoms = list(zip(elements, coordinates, strict=True))
    with calculator.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        for geometry in (coordinates, moved):
            item = batch.execute(
                [geometry], properties=("energy", "forces"), strict=True
            ).items[0]
            assert item.converged and item.executed_backend == "cpu_reference"
            assert item.ks_diagnostic.physical_residual_max < 2e-8
            assert (
                item.ks_diagnostic.scf_domain == "user-expression/physical-semilocal-v1"
            )
            moved_atoms = list(zip(elements, geometry, strict=True))
            molecule = pyscf.gto.M(
                atom=moved_atoms,
                basis=reference_basis,
                unit="Bohr",
                charge=charge,
                spin=multiplicity - 1,
                cart=representation == "cartesian",
                verbose=0,
            )
            with NativeAO(
                moved_atoms,
                basis=calculator._basis,
                representation=calculator._basis.representation,
                charge=charge,
                multiplicity=multiplicity,
            ) as ao:
                state = StationaryKsState.from_native(
                    batch, ao, allow_reference_domain=True
                )
                try:
                    assert state.identity.ingredients == ingredients
                    evaluate, overlap = _independent_reference(
                        molecule,
                        state,
                        scale,
                        ingredients=ingredients,
                        auxiliary_basis=reference_basis
                        if auxiliary is not None
                        else None,
                    )
                    np.testing.assert_allclose(
                        state.overlap, overlap, rtol=0, atol=2e-12
                    )
                    energy, fock, exc = evaluate(state.density)
                    if auxiliary is not None:
                        direct, _ = _independent_reference(
                            molecule, state, scale, ingredients=ingredients
                        )
                        assert abs(energy - direct(state.density)[0]) > 1e-4
                    assert item.energy == pytest.approx(energy, abs=3e-9)
                    assert item.ks_diagnostic.components.xc == pytest.approx(
                        exc, abs=3e-11
                    )
                    np.testing.assert_allclose(state.fock, fock, rtol=0, atol=3e-9)
                    residual = (
                        fock @ state.density @ overlap - overlap @ state.density @ fock
                    )
                    assert np.linalg.norm(residual) < 1e-7
                    # Independently diagonalize the physical Fock in the AO metric.
                    from scipy.linalg import eigh

                    counts = (
                        molecule.nelec[:1] if spin == "unpolarized" else molecule.nelec
                    )
                    np.testing.assert_array_equal(
                        np.count_nonzero(state.occupations, axis=1), counts
                    )
                    for index, (block, count) in enumerate(
                        zip(fock, counts, strict=True)
                    ):
                        _, coefficients = eigh(block, overlap)
                        occupied = coefficients[:, :count]
                        density = occupied @ occupied.T
                        if spin == "unpolarized":
                            density *= 2
                        np.testing.assert_allclose(
                            state.density[index], density, atol=2e-7, rtol=0
                        )
                finally:
                    state._source.close()

            step = 2e-4
            numeric = np.zeros_like(geometry)
            for index in np.ndindex(geometry.shape):
                offset = np.zeros_like(geometry)
                offset[index] = step
                energies = [
                    batch.execute(
                        [geometry + sign * offset], properties=("energy",), strict=True
                    )
                    .items[0]
                    .energy
                    for sign in (1, -1)
                ]
                numeric[index] = -(energies[0] - energies[1]) / (2 * step)
            np.testing.assert_allclose(item.forces, numeric, atol=7e-7, rtol=0)
            np.testing.assert_allclose(item.forces.sum(axis=0), 0, atol=2e-10, rtol=0)


def test_compiled_user_xc_is_explicit_and_distinct(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    tmp_path: Path,
) -> None:
    method = compile_method()
    other = compile_method(formula="-rho_a*rho_b/50")
    assert method.method_ir.identity != other.method_ir.identity
    assert method.method_ir.requirements["ingredients"] == ("rho",)
    with pytest.raises(ValueError, match="must vanish at vacuum"):
        compile_method(formula="-rho_a*rho_b/50 + 1")
    with pytest.raises(ValueError, match="explicit.*compilation"):
        Calculator(method=method.method_ir, basis="sto-3g")
    with pytest.raises(NotImplementedError, match="explicitly compiled CUDA artifact"):
        Calculator(method=method, basis="sto-3g", device="cuda")
    for options in ({"density_fitting": "cpu"}, {"precision": "auto"}):
        with pytest.raises(NotImplementedError, match="Direct FP64"):
            Calculator(method=method, basis="sto-3g", **options)
    atoms = [("H", (0, 0, 0)), ("H", (0, 0, 1.4))]
    corrupt = tmp_path / "invalid.so"
    corrupt.write_bytes(b"not a module")
    for model, diagnostic in (
        (replace(method, _path=corrupt), "binary identity"),
        (replace(method, method_ir=other.method_ir), "expression identity"),
    ):
        calculator = Calculator(method=model, basis="sto-3g")
        with pytest.raises((ValueError, RuntimeError), match=diagnostic):
            calculator.prepare_batch([atoms])


def _inline_hydrogen_basis(
    name: str, exponents: tuple[str, ...], *, representation: str = "cartesian"
) -> BasisSet:
    """Build a compact all-electron hydrogen basis up to len(exponents)-1."""
    return BasisSet(
        name,
        (
            ElementBasis(
                1,
                tuple(
                    BasisShell(angular, (exponent,), (("1.0",),))
                    for angular, exponent in enumerate(exponents)
                ),
            ),
        ),
        BasisProvenance(
            f"inline all-electron {name} fixture",
            "1",
            "CC0-1.0",
            canonical_hash((name, exponents, representation)),
        ),
        representation=representation,
    )


@pytest.mark.parametrize(
    "spin,charge,multiplicity,ingredients,formula",
    [
        pytest.param("unpolarized", 0, 1, ("rho",), FORMULA, id="rks-lda"),
        pytest.param(
            "unpolarized", 0, 1, ("rho", "sigma"), FORMULA + SIGMA, id="rks-gga"
        ),
        pytest.param(
            "polarized",
            1,
            2,
            ("rho", "sigma", "tau"),
            FORMULA + SIGMA + TAU,
            id="uks-meta-gga",
        ),
    ],
)
def test_user_xc_cpu_df_spherical_spd_energy_and_forces(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
    spin: str,
    charge: int,
    multiplicity: int,
    ingredients: tuple[str, ...],
    formula: str,
) -> None:
    """Verify CPU DF-J with genuine spherical d/f harmonic transformations."""
    pyscf = pytest.importorskip("pyscf")
    monkeypatch.setenv("GENERATIVEQC_PROFILE", "off")
    model = compile_method(spin=spin, formula=formula, ingredients=ingredients)
    orbital = _inline_hydrogen_basis(
        "user-xc-sph-spd", ("1.3", "0.8", "0.55"), representation="spherical"
    )
    auxiliary = _inline_hydrogen_basis(
        "user-xc-sph-spdf", ("2.1", "1.2", "0.75", "0.45"), representation="spherical"
    )
    coordinates = np.array([(0.1, -0.2, -0.68), (0.4, 0.15, 0.78)])
    direction = np.array([(-0.05, 0.11, -0.20), (0.10, -0.24, 0.31)])
    atoms = [("H", position) for position in coordinates]
    calculator = Calculator(
        method=model,
        basis=orbital,
        density_tolerance=1e-9,
        density_fitting="cpu",
        auxiliary_basis=auxiliary,
    )
    ref_orbital = _libcint_basis(orbital, ("H",))
    ref_aux = _libcint_basis(auxiliary, ("H",))
    with calculator.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        for geometry in (coordinates, coordinates + 0.1 * direction):
            item = batch.execute(
                [geometry], properties=("energy", "forces"), strict=True
            ).items[0]
            assert item.converged and item.executed_backend == "cpu_reference"
            assert item.ks_diagnostic.physical_residual_max < 3e-8
            moved_atoms = [("H", position) for position in geometry]
            molecule = pyscf.gto.M(
                atom=moved_atoms,
                basis=ref_orbital,
                unit="Bohr",
                charge=charge,
                spin=multiplicity - 1,
                cart=False,
                verbose=0,
            )
            with NativeAO(
                moved_atoms,
                basis=calculator._basis,
                representation=calculator._basis.representation,
                charge=charge,
                multiplicity=multiplicity,
            ) as ao:
                state = StationaryKsState.from_native(
                    batch, ao, allow_reference_domain=True
                )
                try:
                    evaluate, overlap = _independent_reference(
                        molecule,
                        state,
                        1.0,
                        ingredients=ingredients,
                        auxiliary_basis=ref_aux,
                    )
                    np.testing.assert_allclose(
                        state.overlap, overlap, rtol=0, atol=2e-12
                    )
                    energy, fock, exc = evaluate(state.density)
                    direct, _ = _independent_reference(
                        molecule, state, 1.0, ingredients=ingredients
                    )
                    assert abs(energy - direct(state.density)[0]) > 1e-4
                    assert item.energy == pytest.approx(energy, abs=3e-9)
                    assert item.ks_diagnostic.components.xc == pytest.approx(
                        exc, abs=3e-11
                    )
                    np.testing.assert_allclose(state.fock, fock, rtol=0, atol=3e-9)
                finally:
                    state._source.close()
            step = 2e-4
            high, low = (
                batch.execute(
                    [geometry + sign * step * direction],
                    properties=("energy",),
                    strict=True,
                )
                .items[0]
                .energy
                for sign in (1, -1)
            )
            assert np.sum(item.forces * direction) == pytest.approx(
                -(high - low) / (2 * step), abs=7e-7
            )
            np.testing.assert_allclose(item.forces.sum(axis=0), 0, atol=2e-10, rtol=0)


def test_user_xc_df_refuses_unqualified_options(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
) -> None:
    model = compile_method(spin="unpolarized")
    basis = resolve_record(_native.load_library(), "sto-3g", "cartesian")
    atoms = [("H", (0, 0, 0)), ("H", (0, 0, 1.4))]
    for kwargs in (
        {"density_fitting": "auto", "auxiliary_basis": basis},
        {"density_fitting": "cpu", "auxiliary_basis": None},
        {"density_fitting": "cuda", "auxiliary_basis": basis, "device": "cpu"},
    ):
        with pytest.raises(NotImplementedError, match="Direct FP64"):
            Calculator(method=model, basis=basis, **kwargs)
    # Molecular second-order remains Direct CPU RKS only, never DF-J.
    second_order = compile_method(spin="unpolarized", response_order=2)
    df_calc = Calculator(
        method=second_order, basis=basis, density_fitting="cpu", auxiliary_basis=basis
    )
    with pytest.raises(NotImplementedError, match="does not expose public hvp"):
        df_calc.hessian_vector_product(atoms, np.ones((2, 3)))


def test_user_xc_cannot_use_compatibility_forces(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calculator = Calculator(method=compile_method(), basis="sto-3g")
    atoms = [("H", (0, 0, 0)), ("H", (0, 0, 1.4))]
    with calculator.prepare_batch([atoms]) as batch:

        def forbidden(*_args: Any, **_kwargs: Any) -> None:
            pytest.fail("compiled user XC entered a compatibility force adapter")

        monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
        monkeypatch.setattr(batch, "_public_dft_cuda_force", forbidden)
        monkeypatch.setattr(
            batch, "_native_dft_force_eligible", lambda index=None: False
        )
        # CPU executes via the prepared native owner even when the facade's
        # capability query is conservative. No alternate force controller runs.
        native = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert native.converged and np.isfinite(native.forces).all()

        # Exercise the retained CUDA compatibility refusal without a device:
        # only the routing decision is simulated, not CUDA scientific results.
        with monkeypatch.context() as patch:
            patch.setattr(calculator, "_device_name", "cuda")
            with pytest.raises(
                NotImplementedError, match="lacks native analytic forces"
            ):
                batch.execute(properties=("energy", "forces"), strict=True)
        result = batch.execute(properties=("energy",), strict=True).items[0]
        assert result.converged
        assert result.energy == pytest.approx(native.energy, abs=1e-10, rel=0)


@pytest.mark.parametrize("spin,elements,charge,multiplicity,position", CASES[1:5])
@pytest.mark.parametrize(
    "source,ingredients,libxc_name",
    [
        pytest.param(SLATER, ("rho",), "LDA_X", id="slater"),
        pytest.param(PBE_EXCHANGE, ("rho", "sigma"), "GGA_X_PBE", id="pbe_exchange"),
    ],
)
def test_user_formula_matches_libxc_exchange(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    spin: str,
    elements: tuple[str, ...],
    charge: int,
    multiplicity: int,
    position: tuple[tuple[float, ...], ...],
    source: str,
    ingredients: tuple[str, ...],
    libxc_name: str,
) -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft

    model = compile_method(
        spin=spin, formula=source, ingredients=ingredients, language="semilocal"
    )
    coords = np.array([(0.1, -0.2, 0.0), *position])
    atoms = list(zip(elements, coords, strict=True))
    basis = resolve_record(_native.load_library(), "sto-3g", "cartesian")
    reference_basis = _libcint_basis(basis, elements)
    custom = Calculator(method=model, basis=basis, density_tolerance=1e-8)
    with custom.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as test_batch:
        for geometry in (coords, coords + GEOMETRY_SHIFT[: len(coords)]):
            test = test_batch.execute(
                [geometry], properties=("energy", "forces"), strict=True
            ).items[0]
            assert test.converged
            assert test.ks_diagnostic.physical_residual_max < 2e-8
            assert 0 < len(test.ks_diagnostic.history) < 30
            ref_atoms = list(zip(elements, geometry, strict=True))
            with NativeAO(
                ref_atoms,
                basis=custom._basis,
                charge=charge,
                multiplicity=multiplicity,
            ) as ao:
                state = StationaryKsState.from_native(
                    test_batch, ao, allow_reference_domain=True
                )
                try:
                    molecule = pyscf.gto.M(
                        atom=ref_atoms,
                        basis=reference_basis,
                        unit="Bohr",
                        charge=charge,
                        spin=multiplicity - 1,
                        verbose=0,
                    )
                    # Compare independently converged libcint + Libxc with the
                    # same quadrature, not two different grid definitions.
                    restricted = spin == "unpolarized"
                    reference = dft.RKS(molecule) if restricted else dft.UKS(molecule)
                    reference.xc = libxc_name
                    reference.small_rho_cutoff = 0
                    reference.grids.coords = state.grid.points
                    reference.grids.weights = state.grid.weights
                    reference.conv_tol = 1e-12
                    reference.kernel()
                    assert reference.converged
                    assert test.energy == pytest.approx(reference.e_tot, abs=2e-9)
                    density = np.asarray(reference.make_rdm1())
                    fock = np.asarray(reference.get_fock(dm=density))
                    if test.ks_diagnostic.occupations[1] == 0 and not restricted:
                        # Libxc's projected empty-spin point can produce a
                        # nonzero Vxc. For these spin-separable formulas the
                        # exact physical birth Fock is just hcore + total J.
                        fock[1] = reference.get_hcore() + reference.get_j(dm=density[0])
                    np.testing.assert_allclose(
                        state.density,
                        density[None] if restricted else density,
                        atol=5e-8,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        state.fock,
                        fock[None] if restricted else fock,
                        atol=2e-8,
                        rtol=0,
                    )
                finally:
                    state._source.close()
            offset = np.zeros_like(geometry)
            offset[-1, -1] = 2e-4
            plus, minus = [
                test_batch.execute(
                    [geometry + direction * offset], properties=("energy",), strict=True
                )
                .items[0]
                .energy
                for direction in (1, -1)
            ]
            assert test.forces[-1, -1] == pytest.approx((minus - plus) / 4e-4, abs=7e-7)
    with pytest.raises(ValueError, match="proven positive.*vacuum and zero spin"):
        compile_method(spin=spin, formula="rho_a**(1/2)", language="semilocal")


def test_prepared_user_xc_retains_loaded_module_across_geometry(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    tmp_path: Path,
) -> None:
    method = compile_method()
    isolated_module = tmp_path / "example.so"
    copyfile(method._path, isolated_module)
    calculator = Calculator(
        method=replace(method, _path=isolated_module), basis="sto-3g"
    )
    coordinates = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 1.4)])
    with calculator.prepare_batch([[("H", point) for point in coordinates]]) as batch:
        isolated_module.unlink()
        for distance in (1.4, 1.5):
            coordinates[1, 2] = distance
            result = batch.execute(
                [coordinates], properties=("energy", "forces"), strict=True
            ).items[0]
            assert result.converged and np.isfinite(result.forces).all()


def _cpu_reference_library() -> str | None:
    """Bind an explicit oracle by path, or leave default discovery unchanged."""
    variable = "GENERATIVEQC_TEST_USER_XC_CPU_LIBRARY"
    configured = os.environ.get(variable)
    if configured is None:
        return None
    library = Path(configured)
    if not library.is_file():
        pytest.fail(f"{variable} must name an existing library file: {configured!r}")
    return str(library.resolve())


def test_cpu_reference_library_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GENERATIVEQC_TEST_USER_XC_CPU_LIBRARY", raising=False)
    assert _cpu_reference_library() is None

    library = tmp_path / "reference.so"
    library.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GENERATIVEQC_TEST_USER_XC_CPU_LIBRARY", library.name)
    assert _cpu_reference_library() == str(library.resolve())


@pytest.mark.parametrize("configured", ("missing.so", ".", ""))
def test_cpu_reference_library_rejects_invalid_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GENERATIVEQC_TEST_USER_XC_CPU_LIBRARY", configured)
    with pytest.raises(
        pytest.fail.Exception, match="GENERATIVEQC_TEST_USER_XC_CPU_LIBRARY"
    ):
        _cpu_reference_library()


@pytest.mark.skipif(
    not os.environ.get("GENERATIVEQC_TEST_USER_XC_NVCC"),
    reason="explicit CUDA user-XC build and scheduled GPU are required",
)
@pytest.mark.parametrize("spin,elements,charge,multiplicity,position", CASES[:3])
@pytest.mark.parametrize(
    "ingredients,formula,language",
    [
        (("rho",), FORMULA, "polynomial"),
        (("rho", "sigma"), FORMULA + SIGMA, "polynomial"),
        (("rho", "sigma", "tau"), FORMULA + SIGMA + TAU, "polynomial"),
        (("rho",), SLATER, "semilocal"),
        (("rho", "sigma"), SLATER + " + sigma_ab/(1000 + rho_a + rho_b)", "semilocal"),
        (
            ("rho", "sigma", "tau"),
            SLATER + SIGMA + " + xp.log1p(tau_a + tau_b)/500",
            "semilocal",
        ),
    ],
    ids=(
        "lda",
        "gga",
        "meta_gga",
        "slater",
        "nonpolynomial_gga",
        "nonpolynomial_meta_gga",
    ),
)
def test_user_xc_cuda_native_energy_and_forces(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
    spin: str,
    elements: tuple[str, ...],
    charge: int,
    multiplicity: int,
    position: tuple[tuple[float, ...], ...],
    ingredients: tuple[str, ...],
    formula: str,
    language: str,
    request: pytest.FixtureRequest,
) -> None:
    import resource

    cpu_library = _cpu_reference_library()
    monkeypatch.setenv("GENERATIVEQC_PROFILE", "off")
    target = cuda_target_info(os.environ["GENERATIVEQC_TEST_USER_XC_ARCH"])
    compiler = CudaCompilerAdapter(
        Path(os.environ["GENERATIVEQC_TEST_USER_XC_NVCC"]), target
    )
    model = compile_method(
        spin=spin,
        cuda_compiler=compiler,
        ingredients=ingredients,
        formula=formula,
        language=language,
    )
    energy_and_forces = ("energy", "forces")
    positions = np.array([(0.1, -0.2, 0.0), *position])
    atoms = list(zip(elements, positions, strict=True))
    empty_spin = elements == ("H", "H") and charge == 1 and multiplicity == 2
    cuda = Calculator(
        method=model, basis="sto-3g", device="cuda", density_tolerance=1e-8
    )
    with cuda.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        capacity = batch._library.generativeqc_ks_batch_stationary_cuda_capacity_v1
        capacity.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        capacity.restype = ctypes.c_int
        values = (ctypes.c_uint64 * 9)()
        _native.check(batch._library, capacity(batch._batch, 0, values, len(values)))
        assert 0 < max(values) < (1 << 30)
        for index, geometry in enumerate(
            (
                positions,
                positions + [[0.01, 0.02, -0.03], [0.04, -0.02, 0.01]],
            )
        ):
            begin = perf_counter()
            gpu = batch.execute(
                [geometry], properties=energy_and_forces, strict=True
            ).items[0]
            elapsed = perf_counter() - begin
            host_peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            with monkeypatch.context() as reference_environment:
                if cpu_library is not None:
                    reference_environment.setenv("GENERATIVEQC_LIBRARY", cpu_library)
                cpu = Calculator(method=model, basis="sto-3g", density_tolerance=1e-8)
                geometry_atoms = list(zip(elements, geometry, strict=True))
                with cpu.prepare_batch(
                    [geometry_atoms],
                    charges=[charge],
                    multiplicities=[multiplicity],
                    warm_start=False,
                ) as cpu_batch:
                    reference = cpu_batch.execute(
                        properties=energy_and_forces, strict=True
                    ).items[0]
                    if empty_spin:
                        assert reference.ks_diagnostic.occupations[1] == 0
                        cpu_fock = _physical_fock(
                            cpu_batch, cpu, geometry_atoms, charge, multiplicity
                        )
            assert gpu.converged and gpu.executed_backend == "cuda"
            assert gpu.ks_diagnostic.physical_residual_max < 2e-8
            assert gpu.energy == pytest.approx(reference.energy, abs=2e-9)
            np.testing.assert_allclose(gpu.forces, reference.forces, atol=2e-7, rtol=0)
            transport = batch.ks_transport_diagnostics[0]
            assert transport.iterations > 0
            receipt = read_automatic_artifact_diagnostic(batch)
            assert (
                receipt["point_expression_identity"]
                == model.method_ir.primitives[0].expression.identity
            )
            assert receipt["force_profile"] == "user-expression"
            assert receipt["force_schedule"] == "shared-staged"
            assert receipt["force_completed"]
            assert receipt["point_artifact"]["sha256"] == model._cuda_sha256
            assert receipt["force_artifact"] == receipt["force_executable_artifact"]
            workspace = receipt["capacity"]
            assert (
                workspace["device_upper_bytes"] >= workspace["minimum_device_bytes"] > 0
            )
            work = receipt["staged_point_work"]
            assert work["tile_bytes"] > 0 and work["launches"] > 0
            assert work["points"] == gpu.ks_diagnostic.grid_points
            # Linux worker RSS is a process high-water mark, not an estimate
            # of CUDA allocations or a per-calculator host memory claim.
            request.node.user_properties.append(
                (
                    f"geometry_{index}",
                    str(
                        {
                            "energy_forces_seconds": elapsed,
                            "process_peak_rss_kib": host_peak_kib,
                            "transport": transport.to_payload(),
                            "fock_builds": gpu.ks_diagnostic.fock_builds,
                            "workspace": workspace,
                            "stationary_xc_work": work,
                        }
                    ),
                )
            )
            if empty_spin:
                # A zero density makes total energy blind to a wrong empty-spin
                # potential. Verify that block at the initial and moved geometry.
                assert gpu.ks_diagnostic.occupations[1] == 0
                cuda_fock = _physical_fock(
                    batch, cuda, geometry_atoms, charge, multiplicity
                )
                np.testing.assert_allclose(cuda_fock[1], cpu_fock[1], atol=3e-8, rtol=0)
            offset = np.zeros_like(geometry)
            offset[-1, -1] = 2e-4
            high, low = (
                batch.execute(
                    [geometry + sign * offset], properties=("energy",), strict=True
                )
                .items[0]
                .energy
                for sign in (1, -1)
            )
            assert gpu.forces[-1, -1] == pytest.approx(-(high - low) / 4e-4, abs=7e-7)


def _physical_fock(
    batch: Any, calculator: Calculator, atoms: list, charge: int, multiplicity: int
) -> np.ndarray:
    """Download the final physical matrix only for scientific validation."""
    with NativeAO(
        atoms,
        basis=calculator._basis,
        representation=calculator._basis.representation,
        charge=charge,
        multiplicity=multiplicity,
    ) as ao:
        state = StationaryKsState.from_native(batch, ao, allow_reference_domain=True)
        try:
            return state.fock.copy()
        finally:
            state._source.close()


@pytest.mark.skipif(
    not os.environ.get("GENERATIVEQC_TEST_USER_XC_NVCC"),
    reason="requires an explicitly allocated and qualified Slurm CUDA device",
)
@pytest.mark.parametrize(
    "spin,charge,multiplicity,ingredients,formula",
    [
        ("unpolarized", 0, 1, ("rho",), FORMULA),
        ("unpolarized", 0, 1, ("rho", "sigma"), FORMULA + SIGMA),
        ("polarized", 1, 2, ("rho", "sigma", "tau"), FORMULA + SIGMA + TAU),
    ],
)
def test_cuda_user_xc_cartesian_through_d(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
    spin: str,
    charge: int,
    multiplicity: int,
    ingredients: tuple[str, ...],
    formula: str,
) -> None:
    assert os.environ.get("SLURM_JOB_ID")
    assert os.environ.get("SLURMD_NODENAME") in {
        f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
    }
    cpu_library = _cpu_reference_library()
    monkeypatch.setenv("GENERATIVEQC_PROFILE", "off")
    compiler = CudaCompilerAdapter(
        Path(os.environ["GENERATIVEQC_TEST_USER_XC_NVCC"]),
        cuda_target_info(os.environ["GENERATIVEQC_TEST_USER_XC_ARCH"]),
    )
    method = compile_method(
        spin=spin, formula=formula, ingredients=ingredients, cuda_compiler=compiler
    )
    exponents = ("1.3", "0.8", "0.55")
    basis = BasisSet(
        "user-xc-cartesian-spd",
        (
            ElementBasis(
                1,
                tuple(
                    BasisShell(angular, (exponent,), (("1.0",),))
                    for angular, exponent in enumerate(exponents)
                ),
            ),
        ),
        BasisProvenance(
            "inline all-electron s/p/d fixture",
            "1",
            "CC0-1.0",
            canonical_hash(exponents),
        ),
    )
    coordinates = np.array([(0.1, -0.2, -0.68), (0.4, 0.15, 0.78)])
    direction = np.array([(-0.05, 0.11, -0.20), (0.10, -0.24, 0.31)])
    atoms = [("H", position) for position in coordinates]
    properties = ("energy", "forces")
    cuda = Calculator(method=method, basis=basis, device="cuda", density_tolerance=1e-9)
    with cuda.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        for geometry in (coordinates, coordinates + 0.1 * direction):
            result = batch.execute(
                [geometry], properties=properties, strict=True
            ).items[0]
            assert result.converged and result.executed_backend == "cuda"
            assert result.ks_diagnostic.physical_residual_max < 3e-8
            receipt = read_automatic_artifact_diagnostic(batch)
            assert receipt["force_profile"] == "user-expression"
            assert receipt["force_schedule"] == "shared-staged"
            assert receipt["force_artifact"] == receipt["force_executable_artifact"]
            assert receipt["force_completed"]
            moved_atoms = [("H", position) for position in geometry]
            gpu_fock = _physical_fock(batch, cuda, moved_atoms, charge, multiplicity)
            with monkeypatch.context() as environment:
                if cpu_library is not None:
                    environment.setenv("GENERATIVEQC_LIBRARY", cpu_library)
                cpu = Calculator(method=method, basis=basis, density_tolerance=1e-9)
                with cpu.prepare_batch(
                    [moved_atoms],
                    charges=[charge],
                    multiplicities=[multiplicity],
                    warm_start=False,
                ) as reference:
                    expected = reference.execute(
                        properties=properties, strict=True
                    ).items[0]
                    cpu_fock = _physical_fock(
                        reference, cpu, moved_atoms, charge, multiplicity
                    )
            assert result.energy == pytest.approx(expected.energy, abs=3e-9)
            np.testing.assert_allclose(
                result.forces, expected.forces, atol=7e-8, rtol=0
            )
            np.testing.assert_allclose(gpu_fock, cpu_fock, atol=3e-8, rtol=0)
            step = 2e-4
            high, low = (
                batch.execute(
                    [geometry + sign * step * direction],
                    properties=("energy",),
                    strict=True,
                )
                .items[0]
                .energy
                for sign in (1, -1)
            )
            assert np.sum(result.forces * direction) == pytest.approx(
                -(high - low) / (2 * step), abs=7e-7
            )
    if spin == "unpolarized" and ingredients == ("rho",):
        wrong_target = compile_method(
            formula=formula,
            cuda_compiler=CudaCompilerAdapter(compiler.nvcc, cuda_target_info("sm_90")),
        )
        with pytest.raises(RuntimeError, match="CUDA user XC point.*target mismatch"):
            Calculator(method=wrong_target, basis=basis, device="cuda").prepare_batch(
                [atoms]
            )
        cartesian_f = _inline_hydrogen_basis(
            "user-xc-cartesian-spdf",
            ("1.3", "0.8", "0.55", "0.4"),
            representation="cartesian",
        )
        direct_cart_f = Calculator(
            method=method,
            basis=cartesian_f,
            device="cuda",
        )
        with (
            direct_cart_f.prepare_batch([atoms]) as batch,
            pytest.raises(
                NotImplementedError, match="matching packaged stationary consumer"
            ),
        ):
            batch.execute(properties=properties, strict=True)


@pytest.mark.skipif(
    not os.environ.get("GENERATIVEQC_TEST_USER_XC_NVCC"),
    reason="requires an explicitly allocated and qualified Slurm CUDA device",
)
@pytest.mark.parametrize(
    "exponents",
    [
        pytest.param(("1.3", "0.8", "0.55"), id="sph-spd"),
        pytest.param(("1.3", "0.8", "0.55", "0.4"), id="sph-spdf"),
    ],
)
@pytest.mark.parametrize(
    "spin,charge,multiplicity,ingredients,formula",
    [
        pytest.param("unpolarized", 0, 1, ("rho",), FORMULA, id="rks-lda"),
        pytest.param(
            "unpolarized", 0, 1, ("rho", "sigma"), FORMULA + SIGMA, id="rks-gga"
        ),
        pytest.param(
            "polarized",
            1,
            2,
            ("rho", "sigma", "tau"),
            FORMULA + SIGMA + TAU,
            id="uks-meta-gga",
        ),
    ],
)
def test_cuda_user_xc_spherical_through_d_and_f(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
    exponents: tuple[str, ...],
    spin: str,
    charge: int,
    multiplicity: int,
    ingredients: tuple[str, ...],
    formula: str,
) -> None:
    """Qualify spherical Direct s/p/d and s/p/d/f CUDA stationary E+F."""
    assert os.environ.get("SLURM_JOB_ID")
    assert os.environ.get("SLURMD_NODENAME") in {
        f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
    }
    cpu_library = _cpu_reference_library()
    monkeypatch.setenv("GENERATIVEQC_PROFILE", "off")
    compiler = CudaCompilerAdapter(
        Path(os.environ["GENERATIVEQC_TEST_USER_XC_NVCC"]),
        cuda_target_info(os.environ["GENERATIVEQC_TEST_USER_XC_ARCH"]),
    )
    method = compile_method(
        spin=spin, formula=formula, ingredients=ingredients, cuda_compiler=compiler
    )
    basis = _inline_hydrogen_basis(
        f"user-xc-sph-{len(exponents)}", exponents, representation="spherical"
    )
    coordinates = np.array([(0.1, -0.2, -0.68), (0.4, 0.15, 0.78)])
    direction = np.array([(-0.05, 0.11, -0.20), (0.10, -0.24, 0.31)])
    atoms = [("H", position) for position in coordinates]
    properties = ("energy", "forces")
    cuda = Calculator(method=method, basis=basis, device="cuda", density_tolerance=1e-9)
    with cuda.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        for geometry in (coordinates, coordinates + 0.1 * direction):
            result = batch.execute(
                [geometry], properties=properties, strict=True
            ).items[0]
            assert result.converged and result.executed_backend == "cuda"
            assert result.ks_diagnostic.physical_residual_max < 3e-8
            receipt = read_automatic_artifact_diagnostic(batch)
            assert receipt["force_profile"] == "user-expression"
            assert receipt["force_schedule"] == "shared-staged"
            assert receipt["point_artifact"]["sha256"] == method._cuda_sha256
            assert receipt["force_artifact"] == receipt["force_executable_artifact"]
            assert receipt["force_completed"]
            moved_atoms = [("H", position) for position in geometry]
            gpu_fock = _physical_fock(batch, cuda, moved_atoms, charge, multiplicity)
            with monkeypatch.context() as environment:
                if cpu_library is not None:
                    environment.setenv("GENERATIVEQC_LIBRARY", cpu_library)
                cpu = Calculator(method=method, basis=basis, density_tolerance=1e-9)
                with cpu.prepare_batch(
                    [moved_atoms],
                    charges=[charge],
                    multiplicities=[multiplicity],
                    warm_start=False,
                ) as reference:
                    expected = reference.execute(
                        properties=properties, strict=True
                    ).items[0]
                    cpu_fock = _physical_fock(
                        reference, cpu, moved_atoms, charge, multiplicity
                    )
            assert result.energy == pytest.approx(expected.energy, abs=3e-9)
            np.testing.assert_allclose(
                result.forces, expected.forces, atol=7e-8, rtol=0
            )
            np.testing.assert_allclose(gpu_fock, cpu_fock, atol=3e-8, rtol=0)
            step = 2e-4
            high, low = (
                batch.execute(
                    [geometry + sign * step * direction],
                    properties=("energy",),
                    strict=True,
                )
                .items[0]
                .energy
                for sign in (1, -1)
            )
            assert np.sum(result.forces * direction) == pytest.approx(
                -(high - low) / (2 * step), abs=7e-7
            )


@pytest.mark.skipif(
    not os.environ.get("GENERATIVEQC_TEST_USER_XC_NVCC"),
    reason="requires an explicitly allocated and qualified Slurm CUDA device",
)
@pytest.mark.parametrize(
    "representation,orb_exponents,aux_exponents,spin,charge,multiplicity,ingredients,formula",
    [
        pytest.param(
            "cartesian",
            ("1.3", "0.8", "0.55"),
            ("2.1", "1.2", "0.75"),
            "unpolarized",
            0,
            1,
            ("rho",),
            FORMULA,
            id="cart-spd-rks-lda",
        ),
        pytest.param(
            "cartesian",
            ("1.3", "0.8"),
            ("2.1", "1.2", "0.75"),
            "polarized",
            1,
            2,
            ("rho", "sigma", "tau"),
            FORMULA + SIGMA + TAU,
            id="cart-sp-uks-empty-meta-gga",
        ),
        pytest.param(
            "spherical",
            ("1.3", "0.8", "0.55"),
            ("2.1", "1.2", "0.75", "0.45"),
            "unpolarized",
            0,
            1,
            ("rho", "sigma"),
            FORMULA + SIGMA,
            id="sph-spd-rks-gga",
        ),
        pytest.param(
            "spherical",
            ("1.3", "0.8", "0.55", "0.4"),
            ("2.1", "1.2", "0.75", "0.45", "0.3"),
            "polarized",
            1,
            2,
            ("rho", "sigma", "tau"),
            FORMULA + SIGMA + TAU,
            id="sph-spdf-uks-meta-gga",
        ),
    ],
)
def test_cuda_user_xc_df_energy_and_forces(
    compile_method: Callable[..., xc.CompiledExpressionMethod],
    monkeypatch: pytest.MonkeyPatch,
    representation: str,
    orb_exponents: tuple[str, ...],
    aux_exponents: tuple[str, ...],
    spin: str,
    charge: int,
    multiplicity: int,
    ingredients: tuple[str, ...],
    formula: str,
) -> None:
    """Qualify CUDA DF-J E+F for compiled expressions across spins and bases."""
    assert os.environ.get("SLURM_JOB_ID")
    assert os.environ.get("SLURMD_NODENAME") in {
        f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
    }
    cpu_library = _cpu_reference_library()
    monkeypatch.setenv("GENERATIVEQC_PROFILE", "off")
    compiler = CudaCompilerAdapter(
        Path(os.environ["GENERATIVEQC_TEST_USER_XC_NVCC"]),
        cuda_target_info(os.environ["GENERATIVEQC_TEST_USER_XC_ARCH"]),
    )
    method = compile_method(
        spin=spin, formula=formula, ingredients=ingredients, cuda_compiler=compiler
    )
    orbital = _inline_hydrogen_basis(
        f"user-xc-df-orb-{representation}-{len(orb_exponents)}",
        orb_exponents,
        representation=representation,
    )
    auxiliary = _inline_hydrogen_basis(
        f"user-xc-df-aux-{representation}-{len(aux_exponents)}",
        aux_exponents,
        representation=representation,
    )
    coordinates = np.array([(0.1, -0.2, -0.68), (0.4, 0.15, 0.78)])
    direction = np.array([(-0.05, 0.11, -0.20), (0.10, -0.24, 0.31)])
    atoms = [("H", position) for position in coordinates]
    properties = ("energy", "forces")
    cuda = Calculator(
        method=method,
        basis=orbital,
        device="cuda",
        density_tolerance=1e-9,
        density_fitting="cuda",
        auxiliary_basis=auxiliary,
    )
    with cuda.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        for geometry in (coordinates, coordinates + 0.1 * direction):
            result = batch.execute(
                [geometry], properties=properties, strict=True
            ).items[0]
            assert result.converged and result.executed_backend == "cuda"
            assert result.ks_diagnostic.physical_residual_max < 3e-8
            receipt = read_automatic_artifact_diagnostic(batch)
            assert (
                receipt["point_expression_identity"]
                == method.method_ir.primitives[0].expression.identity
            )
            assert receipt["force_profile"] == "user-expression"
            assert receipt["force_schedule"] == "shared-staged"
            assert receipt["point_artifact"]["sha256"] == method._cuda_sha256
            assert receipt["force_artifact"] == receipt["force_executable_artifact"]
            assert receipt["force_completed"]
            moved_atoms = [("H", position) for position in geometry]
            gpu_fock = _physical_fock(batch, cuda, moved_atoms, charge, multiplicity)
            with monkeypatch.context() as environment:
                if cpu_library is not None:
                    environment.setenv("GENERATIVEQC_LIBRARY", cpu_library)
                cpu_df = Calculator(
                    method=method,
                    basis=orbital,
                    density_tolerance=1e-9,
                    density_fitting="cpu",
                    auxiliary_basis=auxiliary,
                )
                with cpu_df.prepare_batch(
                    [moved_atoms],
                    charges=[charge],
                    multiplicities=[multiplicity],
                    warm_start=False,
                ) as reference:
                    expected = reference.execute(
                        properties=properties, strict=True
                    ).items[0]
                    cpu_fock = _physical_fock(
                        reference, cpu_df, moved_atoms, charge, multiplicity
                    )
                cpu_direct = Calculator(
                    method=method, basis=orbital, density_tolerance=1e-9
                )
                with cpu_direct.prepare_batch(
                    [moved_atoms],
                    charges=[charge],
                    multiplicities=[multiplicity],
                    warm_start=False,
                ) as direct_ref:
                    direct_energy = (
                        direct_ref.execute(properties=("energy",), strict=True)
                        .items[0]
                        .energy
                    )
            # Confirm genuine fitted Coulomb rather than silent Direct fallback.
            assert abs(result.energy - direct_energy) > 1e-4
            assert result.energy == pytest.approx(expected.energy, abs=3e-9)
            np.testing.assert_allclose(
                result.forces, expected.forces, atol=7e-8, rtol=0
            )
            np.testing.assert_allclose(gpu_fock, cpu_fock, atol=3e-8, rtol=0)
            step = 2e-4
            high, low = (
                batch.execute(
                    [geometry + sign * step * direction],
                    properties=("energy",),
                    strict=True,
                )
                .items[0]
                .energy
                for sign in (1, -1)
            )
            assert np.sum(result.forces * direction) == pytest.approx(
                -(high - low) / (2 * step), abs=7e-7
            )
    if representation == "cartesian" and spin == "unpolarized":
        # Place the auxiliary metric's smaller eigenvalue directly on the fixed
        # cutoff boundary: energy still converges, while analytic forces must
        # fail closed rather than use a discontinuous metric response or CPU.
        from math import erf, pi, sqrt

        alpha = 1.2
        distance = float(np.linalg.norm(coordinates[1] - coordinates[0]))
        t = 0.5 * alpha * distance * distance
        f0 = 0.5 * sqrt(pi / t) * erf(sqrt(t))
        cutoff = (1.0 - f0) / (1.0 + f0)
        boundary_aux = _inline_hydrogen_basis(
            "user-xc-df-boundary-aux", ("1.2",), representation="cartesian"
        )
        boundary_cuda = Calculator(
            method=method,
            basis=orbital,
            device="cuda",
            density_fitting="cuda",
            auxiliary_basis=boundary_aux,
            density_fitting_relative_threshold=cutoff,
        )
        with boundary_cuda.prepare_batch([atoms], warm_start=False) as boundary_batch:
            assert not boundary_batch._native_dft_force_eligible(0)
            energy_only = boundary_batch.execute(
                properties=("energy",), strict=True
            ).items[0]
            assert energy_only.converged and energy_only.executed_backend == "cuda"
            with pytest.raises(
                (ValueError, NotImplementedError),
                match=r"does not support properties: forces|matching packaged stationary consumer",
            ):
                boundary_batch.execute(properties=properties, strict=True)


@pytest.mark.parametrize(
    "ingredients,source",
    [
        (("rho", "sigma"), FORMULA + SIGMA),
        (("rho", "sigma", "tau"), FORMULA + SIGMA + TAU),
    ],
)
def test_declared_features_replay_and_dual_derivatives(
    ingredients: tuple[str, ...],
    source: str,
) -> None:
    formula = xc.expression(source, ingredients=ingredients)
    assert xc.UserExpression.loads(formula.dumps()).to_payload() == formula.to_payload()
    program = xc.expression_program(formula, order=2)
    point = np.array([0.37, 0.02, 0.18, -0.01, 0.015, 0.11, 0.009])[
        : len(program.features)
    ]
    graph, outputs = program.scalar_graph()
    values = dict(zip(program.features, point, strict=True))
    observed = [graph.evaluate(output, values) for output in outputs]
    alpha, beta, sigma_aa, sigma_ab, sigma_bb = point[:5]
    energy = (
        -alpha * beta / 70
        - (alpha**2 + beta**2) / 110
        + (sigma_aa + sigma_bb) / 300
        + sigma_ab * (alpha + beta) / 500
    )
    gradient = [
        -beta / 70 - alpha / 55 + sigma_ab / 500,
        -alpha / 70 - beta / 55 + sigma_ab / 500,
        1 / 300,
        (alpha + beta) / 500,
        1 / 300,
    ]
    hessian = np.zeros((len(point), len(point)))
    hessian[0, 0] = hessian[1, 1] = -1 / 55
    hessian[0, 1] = hessian[1, 0] = -1 / 70
    hessian[:2, 3] = hessian[3, :2] = 1 / 500
    if "tau" in ingredients:
        tau_a, tau_b = point[5:]
        energy += tau_a / 200 + tau_b / 180 + (alpha * tau_a + beta * tau_b) / 1000
        gradient[0] += tau_a / 1000
        gradient[1] += tau_b / 1000
        gradient.extend([1 / 200 + alpha / 1000, 1 / 180 + beta / 1000])
        hessian[0, 5] = hessian[5, 0] = hessian[1, 6] = hessian[6, 1] = 1 / 1000
    expected = [energy, *gradient, *hessian[np.triu_indices(len(point))]]
    np.testing.assert_allclose(observed, expected, rtol=5e-15, atol=1e-19)
