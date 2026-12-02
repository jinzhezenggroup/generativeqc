"""Graph-based mixed DF admission and complete independently reconverged forces.

Real CUDA endpoints require GENERATIVEQC_DFT_CUDA_TEST=1 inside a finite Slurm
allocation. PySCF is an oracle only: full-range J/K are fitted, while omega-
dependent exchange is exact, matching the native mixed provider contract.
"""

from __future__ import annotations

import ast
import ctypes as ct
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import Atom, Calculator, KsOptions, Primitive, Shell
from generativeqc.ks import (
    cuda_mixed_density_fitted_force_eligible,
    cuda_range_only_force_basis_eligible,
    mixed_density_fitted_force_eligible,
    split_hybrid_df_force_admitted,
)
from generativeqc_compiler.dft.grid import GridSpec, MolecularGrid
from generativeqc_compiler.method import (
    MethodSpec,
    compile_ks_execution_plan,
    original_nonlocal_correlation,
    resolve_method,
)
from generativeqc_compiler.method.spec import RangeSeparatedExchangePrimitive
from generativeqc_compiler.method.stationary_cuda import (
    COMPOSITE_STATIONARY_CUDA_EXTERNAL_SOURCES,
    stationary_external_provider_sources,
)
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)
from generativeqc_compiler.tensor import execute

CPU_MIXED_SYMBOL = "generativeqc_ks_snapshot_cpu_mixed_integral_gradient_v1"


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_range_only_df_force_admission_requires_the_native_source_inventory(
    spin: str,
) -> None:
    """A range correction does not imply a nonlocal-correlation feature lease."""
    pure = resolve_method("PBE", spin=spin)
    ranges = tuple(
        primitive
        for primitive in resolve_method("CAM-B3LYP", spin=spin).primitives
        if isinstance(primitive, RangeSeparatedExchangePrimitive)
    )
    method = replace(
        pure,
        identifier="independent-range-only-label",
        primitives=(*pure.primitives, *ranges),
    )
    assert mixed_density_fitted_force_eligible(method, backend="cuda")
    assert not mixed_density_fitted_force_eligible(method, backend="cpu")
    assert not mixed_density_fitted_force_eligible(method, backend="unsupported")
    equal = replace(
        method,
        primitives=(
            *pure.primitives,
            *(replace(primitive, coefficient=Fraction(1, 5)) for primitive in ranges),
        ),
    )
    assert not mixed_density_fitted_force_eligible(equal, backend="cuda")


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_mixed_df_admission_uses_semantics_not_method_name(spin: str) -> None:
    method = resolve_method("WB97M-V", spin=spin)
    assert cuda_mixed_density_fitted_force_eligible(method)
    renamed = replace(method, identifier="unrelated-functional-label")
    assert cuda_mixed_density_fitted_force_eligible(renamed)
    assert mixed_density_fitted_force_eligible(renamed, backend="cpu")
    assert not mixed_density_fitted_force_eligible(renamed, backend="unsupported")
    for identifier in ("PBE", "PBE0", "CAM-B3LYP", "R2SCAN", "WB97X-V"):
        assert not cuda_mixed_density_fitted_force_eligible(
            resolve_method(identifier, spin=spin)
        )
    assert not mixed_density_fitted_force_eligible(
        resolve_method("WB97X-V", spin=spin), backend="cpu"
    )
    assert not cuda_mixed_density_fitted_force_eligible(None)


@pytest.mark.parametrize(
    "capability",
    (
        "cuda_ks",
        "native_range_exchange",
        "native_nonlocal_correlation",
        "cuda_nonlocal_correlation",
        "molecular_nonlocal_domain",
    ),
)
def test_mixed_df_requires_every_generated_provider_capability(
    capability: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import ks

    method = resolve_method("WB97M-V", spin="unpolarized")
    record = dict(ks._native_semilocal_record(method))
    record[capability] = False
    monkeypatch.setattr(ks, "_native_semilocal_record", lambda method: record)
    assert not cuda_mixed_density_fitted_force_eligible(method)


@pytest.mark.parametrize(
    "override,expected",
    (
        ({}, True),
        ({"_device_name": "cpu"}, True),
        ({"_precision_mode": "auto"}, False),
        ({"_basis": "def2-qzvp"}, False),
        ({"_automatic_libxc_name": "unqualified"}, False),
        (
            {"_dispersion_method_ir": resolve_method("R2SCAN-D4(BJ-EEQ-ATM)")},
            False,
        ),
        ({"ecp": True}, False),
        ({"schedule": "host_unfused"}, False),
        ({"fitted": False}, False),
    ),
)
def test_public_mixed_df_gate_preserves_owner_boundaries(
    override: dict[str, Any], expected: bool
) -> None:
    _assert_public_mixed_df_gate(
        resolve_method("WB97M-V", spin="unpolarized"), override, expected
    )


def _assert_public_mixed_df_gate(
    method: Any, override: dict[str, Any], expected: bool
) -> None:
    """Execute the actual public predicate without loading a CUDA library."""
    from generativeqc import _native
    from generativeqc._df_precision import fitted_scf_budget_admitted
    from generativeqc.ks import cuda_nonlocal_force_basis_eligible

    owner = SimpleNamespace(
        _device_name="cuda",
        # Exercise a typed electronic graph, not the legacy PBE-D4 selector.
        _method=(
            _native.METHOD_PBE_UKS
            if method.spin == "polarized"
            else _native.METHOD_PBE_RKS
        ),
        _precision_mode=_native.PRECISION_FP64,
        _basis="sto-3g",
        _automatic_libxc_name=None,
        _compiled_user_xc=None,
        _dispersion_method_ir=None,
        _ks_options=SimpleNamespace(
            method_ir=method,
            execution_plan=compile_ks_execution_plan(method),
            xc_schedule=override.get("schedule", "device_fused"),
        ),
    )
    for attribute, value in override.items():
        if attribute.startswith("_"):
            setattr(owner, attribute, value)
    owner._density_fitted_composite_force_eligible = MethodType(
        Calculator._density_fitted_composite_force_eligible, owner
    )
    source = (
        Path(__file__).resolve().parents[2] / "python/generativeqc/calculator.py"
    ).read_text()
    assignment = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "density_fitted_force"
            for target in node.targets
        )
    )
    namespace = {
        "self": owner,
        "_native": _native,
        # This range-separated route requests no application budget. Use the
        # admission helper to preserve the strict precision fallback boundary.
        "fitted_budget": fitted_scf_budget_admitted(owner, None),
        "basis_has_ecp": override.get("ecp", False),
        "density_fitting_mode": (
            _native.DENSITY_FITTING_CUDA
            if override.get("fitted", True)
            else _native.DENSITY_FITTING_NONE
        ),
        "cuda_nonlocal_force_basis_eligible": cuda_nonlocal_force_basis_eligible,
        "cuda_range_only_force_basis_eligible": cuda_range_only_force_basis_eligible,
        "cuda_mixed_density_fitted_force_eligible": cuda_mixed_density_fitted_force_eligible,
        "mixed_density_fitted_force_eligible": mixed_density_fitted_force_eligible,
        "split_hybrid_df_force_admitted": split_hybrid_df_force_admitted,
    }
    exec(  # noqa: S102 - Only the local repository's public predicate is executed.
        compile(ast.Module(body=[assignment], type_ignores=[]), str(__file__), "exec"),
        namespace,
    )
    assert namespace["density_fitted_force"] is expected


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
@pytest.mark.parametrize("angular_momentum", (0, 1, 2, 3, 4))
def test_public_range_only_gate_matches_the_ordinary_geometry_domain(
    spin: str, angular_momentum: int
) -> None:
    """Reject f shells before preparation; do not narrow the separate NLC owner."""
    basis = (Shell(0, angular_momentum, (Primitive(1.0, 1.0),)),)
    method = resolve_method(
        MethodSpec(
            "PBE-range-basis-control",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            short_range_exchange=Fraction(1, 5),
            long_range_exchange=Fraction(13, 20),
            range_omega=Fraction(33, 100),
        ),
        spin=spin,
    )
    pure = resolve_method("PBE", spin=spin)
    method = replace(
        pure,
        identifier=method.identifier,
        primitives=(
            *pure.primitives,
            *(
                primitive
                for primitive in method.primitives
                if isinstance(primitive, RangeSeparatedExchangePrimitive)
            ),
        ),
    )
    _assert_public_mixed_df_gate(method, {"_basis": basis}, angular_momentum <= 2)
    _assert_public_mixed_df_gate(
        resolve_method("WB97M-V", spin=spin),
        {"_basis": basis},
        angular_momentum <= 3,
    )


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
@pytest.mark.parametrize("long_coefficient", (Fraction(4, 5), Fraction(19, 100)))
def test_other_functional_graphs_share_the_composite_inventory(
    spin: str, long_coefficient: Fraction, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Future provider promotion needs metadata, not a new functional dispatch."""
    from generativeqc import ks

    method = resolve_method(
        MethodSpec(
            "custom-PBE-range-VV10",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            short_range_exchange=Fraction(19, 100),
            long_range_exchange=long_coefficient,
            range_omega=Fraction(2, 5),
            nonlocal_correlation=original_nonlocal_correlation("vv10"),
        ),
        spin=spin,
    )
    plan = StationaryGradientPlan(method, StationaryMeanField(SCF_POINT_MODEL))
    assert (
        stationary_external_provider_sources(plan)
        == COMPOSITE_STATIONARY_CUDA_EXTERNAL_SOURCES
    )
    assert not cuda_mixed_density_fitted_force_eligible(method)
    record = dict(ks._native_semilocal_record(resolve_method("WB97M-V", spin=spin)))
    record["scf_domain"] = SCF_POINT_MODEL
    monkeypatch.setattr(ks, "_native_semilocal_record", lambda method: record)
    assert cuda_mixed_density_fitted_force_eligible(method) == (
        long_coefficient != Fraction(19, 100)
    )
    assert mixed_density_fitted_force_eligible(method, backend="cpu") == (
        long_coefficient != Fraction(19, 100)
    )


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_mixed_df_lr_weights_use_the_shared_exchange_algebra(spin: str) -> None:
    """The CPU correction is delta K_LR, not a second exact SR/LR Hamiltonian."""
    method = resolve_method("WB97M-V", spin=spin)
    plan = StationaryGradientPlan(method, StationaryMeanField(SCF_POINT_MODEL))
    short, long = (
        plan.range_exchange_primitive("exchange_" + region + "_range")
        for region in ("short", "long")
    )
    density = np.array([[0.7, 0.2], [0.1, 0.4]])[: plan.spin_blocks]
    feeds = {"density_left": density, "density_right": density[:, ::-1].copy()}
    correction = execute(
        plan.integral_block(
            "exchange_long_range", terms=2, mixed_density_fitted_correction=True
        ).weights,
        feeds,
    ).outputs["weights"]
    factor = -float(long.coefficient - short.coefficient) * (
        0.5 if spin == "polarized" else 0.25
    )
    np.testing.assert_allclose(
        correction, factor * np.sum(density * density[:, ::-1], axis=0), atol=1e-15
    )
    with pytest.raises(ValueError, match="matched SR/LR"):
        plan.integral_block(
            "exchange_short_range", terms=2, mixed_density_fitted_correction=True
        )


def _mixed_pyscf_energy(
    calc: Calculator,
    raw_atoms: list[tuple[str, tuple[float, ...]]],
    spin: int,
    *,
    fitted_range: bool = False,
) -> float:
    """Rebuild both auxiliary centers and both moving quadratures for each call."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import df, dft, gto, scf

    from tools._pyscf_vv10_domain import vv10_density_domain

    pyscf.lib.num_threads(1)
    atoms = tuple(Atom.from_value(atom) for atom in raw_atoms)
    labels = [f"{symbol}{index}" for index, (symbol, _) in enumerate(raw_atoms)]

    def basis_dict(selected: Any) -> dict[str, list]:
        result: dict[str, list] = {label: [] for label in labels}
        for shell in calc._shells_for_atoms(atoms, selected):
            result[labels[shell.atom_index]].append(
                [
                    shell.angular_momentum,
                    *[
                        (primitive.exponent, primitive.coefficient)
                        for primitive in shell.primitives
                    ],
                ]
            )
        return result

    mol = gto.M(
        atom=[
            (label, atom.position) for label, atom in zip(labels, atoms, strict=True)
        ],
        basis=basis_dict(calc._basis),
        unit="Bohr",
        cart=calc._representation_name == "cartesian",
        spin=spin,
        verbose=0,
    )
    fitted = df.DF(mol, auxbasis=basis_dict(calc._auxiliary_basis)).build()
    mean_field = dft.UKS(mol) if spin else dft.RKS(mol)
    mean_field.xc = "WB97M_V"
    range_providers: dict[float, Any] = {}

    def fitted_range_provider(omega: float) -> Any:
        """Match the declared relative cutoff in normalized auxiliary coordinates.

        PySCF's default Cholesky keeps tiny Cartesian metric modes that the
        native relative-eigenvalue contract discards. Explicit auxiliary
        snapshots also have their own representation, independent of the orbital
        basis. Build both operators from libcint and NumPy with those contracts.
        """
        if omega not in range_providers:
            auxiliary = fitted.auxmol.copy()
            auxiliary.cart = (
                getattr(
                    calc._auxiliary_basis, "representation", calc._representation_name
                )
                == "cartesian"
            )
            scales = 1 / np.sqrt(np.diag(auxiliary.intor("int1e_ovlp")))
            with mol.with_range_coulomb(omega), auxiliary.with_range_coulomb(omega):
                metric = auxiliary.intor("int2c2e") * scales[:, None] * scales[None, :]
                if mol.cart == auxiliary.cart:
                    three_center = df.incore.aux_e2(mol, auxiliary, aosym="s2ij")
                else:
                    # libcint's public three-center wrapper requires matching
                    # representations. Transform its independent Cartesian
                    # tensor explicitly instead of silently changing the fit.
                    orbital_cart, auxiliary_cart = mol.copy(), auxiliary.copy()
                    orbital_cart.cart = auxiliary_cart.cart = True
                    raw = df.incore.aux_e2(orbital_cart, auxiliary_cart, aosym="s1")
                    if not mol.cart:
                        transform = mol.cart2sph_coeff()
                        raw = np.einsum("ci,dj,cdp->ijp", transform, transform, raw)
                    if not auxiliary.cart:
                        raw = raw @ auxiliary.cart2sph_coeff()
                    three_center = raw[np.tril_indices(mol.nao_nr())]
            eigenvalues, eigenvectors = np.linalg.eigh(metric)
            retained = eigenvalues > (
                eigenvalues[-1] * calc._density_fitting_relative_threshold
            )
            whitening = (eigenvectors[:, retained] / np.sqrt(eigenvalues[retained])).T
            provider = df.DF(mol)
            provider._cderi = np.ascontiguousarray(
                whitening @ (three_center * scales).T
            )
            range_providers[omega] = provider
        return range_providers[omega]

    def get_jk(
        molecule: Any,
        density: np.ndarray,
        hermi: int = 1,
        with_j: bool = True,
        with_k: bool = True,
        omega: float | None = None,
    ) -> Any:
        if omega is not None and omega != 0:
            if fitted_range:
                return fitted_range_provider(omega).get_jk(
                    density, hermi, with_j, with_k
                )
            return scf.hf.get_jk(
                molecule, density, hermi, with_j=with_j, with_k=with_k, omega=omega
            )
        provider = fitted_range_provider(0.0) if fitted_range else fitted
        return provider.get_jk(density, hermi, with_j, with_k)

    mean_field.get_jk = get_jk
    grid = MolecularGrid(atoms, calc.ks_options.grid, multiplicity=spin + 1).explicit()
    for quadrature in (mean_field.grids, mean_field.nlcgrids):
        quadrature.coords = np.asarray(grid.points)
        quadrature.weights = np.asarray(grid.weights)
        quadrature.non0tab = None
    mean_field.small_rho_cutoff = 0
    mean_field.conv_tol = 1e-12
    mean_field.conv_tol_grad = 1e-10
    mean_field.max_cycle = 200
    # This is a matched-domain force oracle, including every displaced point.
    # Preserve upstream CPU defaults outside this explicit qualification scope.
    with vv10_density_domain(1e-10):
        energy = mean_field.kernel(dm0=mean_field.get_init_guess(key="1e"))
    assert mean_field.converged
    return float(energy)


@pytest.fixture(autouse=True)
def explicit_legacy_mixed_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep qualifying the retained Direct-LR mode independently of full RI-K."""
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")


def test_cpu_mixed_snapshot_is_revoked_by_warm_replay() -> None:
    from generativeqc._ks_snapshot import NativeKsSnapshot

    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.15, 0.13, 1.5))]
    calc = Calculator(
        method="wb97m-v",
        basis="sto-3g",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
        ),
    )
    with calc.prepare_batch([atoms], warm_start=True) as batch:
        batch.execute(strict=True, properties=("energy",))
        snapshot = NativeKsSnapshot(batch, 0)
        try:
            snapshot.check_current()
            batch.execute(strict=True, properties=("energy",))
            with pytest.raises(ValueError, match="stale"):
                snapshot.mixed_density_fitted_integral_derivatives(
                    2, 256 << 20, lr_correction=np.zeros((2, 3))
                )
        finally:
            snapshot.close()


def test_cpu_native_mixed_lr_lease_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the legacy bounded route and verify transactional native leases."""
    from generativeqc import _native
    from generativeqc._ks_snapshot import NativeKsSnapshot

    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.15, 0.13, 1.5))]
    calculator = Calculator(
        method="wb97m-v",
        basis="sto-3g",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
        ),
    )
    if not hasattr(calculator._library, CPU_MIXED_SYMBOL):
        pytest.skip("native CPU mixed integral source is not packaged")
    public_atoms = [Atom.from_value(atom) for atom in atoms]
    with calculator.prepare_batch([atoms], warm_start=True) as batch:
        batch.execute(strict=True, properties=("energy",))
        native_force, work = batch._public_dft_cpu_force(0, public_atoms)
        assert work["range_exchange_native_route"] == "prepared-cpu-mixed-df"
        with monkeypatch.context() as patch:
            patch.setattr(calculator._library, CPU_MIXED_SYMBOL, None)
            fallback_force, fallback_work = batch._public_dft_cpu_force(0, public_atoms)
        assert "range_exchange_native_route" not in fallback_work
        np.testing.assert_allclose(native_force, fallback_force, atol=2e-9, rtol=0)

        snapshot = NativeKsSnapshot(batch, 0)
        try:
            range_cap = work["native_range_numeric_bytes"]
            publication_cap = work["native_integral_resources"][
                "compact_source_publication_host_peak_bytes"
            ]
            exact = snapshot.cpu_mixed_integral_derivatives(
                len(atoms), publication_cap, range_cap
            )
            assert exact is not None
            assert exact[2]["native_range_numeric_bytes"] == range_cap

            evaluate = getattr(calculator._library, CPU_MIXED_SYMBOL)
            values = np.full(15 * len(atoms), 2.0, dtype=np.float64)
            receipt = np.full(13, 3, dtype=np.uint64)

            def evaluate_into(count: int, host_cap: int, lr_cap: int) -> int:
                return evaluate(
                    batch._batch,
                    snapshot._handle,
                    values.ctypes.data_as(ct.POINTER(ct.c_double)),
                    count,
                    host_cap,
                    lr_cap,
                    receipt.ctypes.data_as(ct.POINTER(ct.c_uint64)),
                    receipt.size,
                )

            assert (
                evaluate_into(values.size - 1, publication_cap, range_cap)
                == _native.STATUS_INVALID_ARGUMENT
            )
            assert (
                evaluate_into(values.size, publication_cap - 1, range_cap)
                == _native.STATUS_OUT_OF_MEMORY
            )
            assert (
                evaluate_into(values.size, publication_cap, range_cap - 1)
                == _native.STATUS_OUT_OF_MEMORY
            )
            batch.execute(strict=True, properties=("energy",))
            assert (
                evaluate_into(values.size, publication_cap, range_cap)
                != _native.STATUS_SUCCESS
            )
            np.testing.assert_array_equal(values, 2.0)
            np.testing.assert_array_equal(receipt, 3)
        finally:
            snapshot.close()


def test_cpu_mixed_host_budget_rejects_before_snapshot_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from generativeqc import _cpu_force_resources
    from generativeqc._dft_gradient import StationaryKsState

    original_inventory = _cpu_force_resources.cpu_force_inventory

    def oversized_inventory(basis: Any, **options: Any) -> Any:
        metadata = SimpleNamespace(
            natom=basis.natom,
            nao=2048,
            nprimitive=basis.nprimitive,
            shells=basis.shells,
        )
        return original_inventory(metadata, **options)

    monkeypatch.setattr(
        _cpu_force_resources, "cpu_force_inventory", oversized_inventory
    )

    def unexpected_export(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(
            "insufficient host budget must reject before snapshot export"
        )

    monkeypatch.setattr(StationaryKsState, "from_native", unexpected_export)
    atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.1, 1.43, 1.1)),
        ("H", (-0.15, -1.45, 1.12)),
    ]
    calc = Calculator(
        method="wb97m-v",
        basis="def2-svp",
        device="cpu",
        density_fitting="auto",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
        ),
    )
    with (
        calc.prepare_batch([atoms]) as batch,
        pytest.raises(ValueError, match="additional-host byte budget"),
    ):
        batch._public_dft_cpu_force(0, tuple(Atom.from_value(atom) for atom in atoms))


@pytest.mark.parametrize(
    "spin,representation,basis_name",
    (
        (0, "cartesian", "sto-3g"),
        (0, "spherical", "sto-3g"),
        (1, "cartesian", "sto-3g"),
        (1, "spherical", "sto-3g"),
        (0, "spherical", "sto-3g-water"),
        (0, "spherical", "def2-svp"),
        # Keep the spherical def2-TZVP full-component oracle routine.
        # The Cartesian and higher-spin def2-TZVP replays cost 234/203 s
        # each in PR #2967 and repeat the full 3N displaced SCF matrix.
        # Cartesian and open-shell def2-SVP remain routine; run the full
        # high-basis combinations scheduled/manual instead of dropping them.
        (0, "spherical", "def2-tzvp"),
        (0, "cartesian", "def2-svp"),
        pytest.param(0, "cartesian", "def2-tzvp", marks=pytest.mark.ci_nightly),
        (2, "spherical", "def2-svp"),
        pytest.param(2, "spherical", "def2-tzvp", marks=pytest.mark.ci_nightly),
    ),
)
@pytest.mark.parametrize(
    "device,force_route",
    (("cpu", "compatibility"), ("cuda", "native"), ("cuda", "compatibility")),
)
def test_complete_mixed_df_forces_against_independent_energies(
    spin: int,
    representation: str,
    basis_name: str,
    device: str,
    force_route: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device == "cuda" and os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an allocated native CUDA library/device")
    if device == "cuda":
        assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID"), (
            "real GPU tests require a Slurm or LSF allocation"
        )
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.15, 0.13, 1.5))]
    if spin:
        atoms.append(("H", (1.8, -0.1, -0.3)))
    if basis_name != "sto-3g":
        atoms = [
            ("O", (0.02, -0.03, 0.04)),
            ("H", (0.1, 1.43, 1.1)),
            ("H", (-0.15, -1.45, 1.12)),
        ]
    calc = Calculator(
        method="wb97m-v-uks" if spin else "wb97m-v-rks",
        basis=basis_name.removesuffix("-water"),
        basis_representation=representation,
        device=device,
        density_fitting="auto",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
        ),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    assert "forces" in calc.capabilities.supported_properties
    with calc.prepare_batch(
        [atoms], multiplicities=[spin + 1], warm_start=True
    ) as batch:
        # Keep the native endpoint and retained Python consumer in separate
        # owners: an explicit compatibility call may consume a final-state lease.
        compatibility = device == "cuda" and force_route == "compatibility"
        if force_route == "compatibility":
            monkeypatch.setattr(
                batch, "_native_dft_force_eligible", lambda index=None: False
            )
        elif device == "cuda":
            assert batch._native_dft_force_eligible(0)
        cpu_work = []
        if device == "cpu":
            original_consumer = batch._public_dft_cpu_force

            def consume_cpu(index: int, current_atoms: Any) -> Any:
                result = original_consumer(index, current_atoms)
                cpu_work.append(result[1])
                return result

            batch._public_dft_cpu_force = consume_cpu
        cold = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        cold_reserve = (
            batch._stationary_cuda_execution.last_work[
                "native_integral_additional_device_reserve_bytes"
            ]
            if compatibility
            else None
        )
        warm = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        work = (
            batch._stationary_cuda_execution.last_work
            if compatibility
            else cpu_work[-1]
            if device == "cpu"
            else {}
        )
        assert cold.converged and warm.converged
        assert (
            cold.executed_backend
            == warm.executed_backend
            == ("cpu_reference" if device == "cpu" else device)
        )
        assert warm.energy == pytest.approx(cold.energy, abs=2e-10)
        np.testing.assert_allclose(warm.forces, cold.forces, atol=2e-8, rtol=0)
        if compatibility:
            assert work["prepared_execution_reused"]
            assert cold_reserve > 0
            assert (
                work["native_integral_additional_device_reserve_bytes"] == cold_reserve
            )
            assert work["additional_bounds_exclude_df_response"]
            assert work["native_integral_resources"][
                "additional_device_peak_includes_lazy_lr"
            ]
            assert work["nonlocal_feature_d2h_bytes"] == 0
            assert work["nonlocal_seed_h2d_bytes"] == 0
        elif device == "cpu":
            assert (
                work["stationary_integral_derivative_route"]
                == "prepared-mixed-density-fitted"
            )
            assert work["integral_quartet_passes"] == 1
            assert work["range_exchange_primitive_records"] > 0
            assert work["primitive_records"] == work["primitive_record_bound"]
            assert not work["density_fitted_response_resources_included"]
            if (
                basis_name == "sto-3g"
                and os.environ.get("GENERATIVEQC_TEST_CPU_FORCE_AOT") == "1"
            ):
                assert work["range_exchange_native_route"] == "prepared-cpu-mixed-df"
                assert work["range_exchange_runtime_compilations"] == 0
        assert cold.energy == pytest.approx(
            _mixed_pyscf_energy(calc, atoms, spin), abs=2e-8
        )
        step = 2e-4
        oracle_gradient = np.zeros((len(atoms), 3))
        for atom_index in range(len(atoms)):
            for axis in range(3):
                energies = []
                for direction in (1, -1):
                    displaced = list(atoms)
                    position = list(atoms[atom_index][1])
                    position[axis] += direction * step
                    displaced[atom_index] = (atoms[atom_index][0], tuple(position))
                    energies.append(_mixed_pyscf_energy(calc, displaced, spin))
                oracle_gradient[atom_index, axis] = (energies[0] - energies[1]) / (
                    2 * step
                )
        np.testing.assert_allclose(cold.forces, -oracle_gradient, atol=3e-6, rtol=0)
        np.testing.assert_allclose(cold.forces.sum(axis=0), 0, atol=2e-9, rtol=0)
        moved = list(atoms)
        moved[1] = (
            "H",
            tuple(
                position + delta
                for position, delta in zip(
                    atoms[1][1], (0.03, -0.02, 0.04), strict=True
                )
            ),
        )
        rebound = batch.execute(
            coordinates=([position for _, position in moved],),
            strict=True,
            properties=("energy", "forces"),
        ).items[0]
    fresh = calc.singlepoint(
        moved, multiplicity=spin + 1, properties=("energy", "forces")
    )
    assert rebound.energy == pytest.approx(fresh.energy, abs=2e-10)
    np.testing.assert_allclose(rebound.forces, fresh.forces, atol=2e-8, rtol=0)
    assert rebound.energy == pytest.approx(
        _mixed_pyscf_energy(calc, moved, spin), abs=2e-8
    )
