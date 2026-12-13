"""End-to-end CPU and CUDA high-angular and DF force contracts for automatic Libxc."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import BasisProvenance, BasisSet, Calculator, ElementBasis
from generativeqc.automatic_artifacts import read_automatic_artifact_diagnostic
from generativeqc.basis import BasisShell
from generativeqc.ks import AUTOMATIC_SCF_DOMAIN
from generativeqc_compiler.common.provenance import canonical_hash

if TYPE_CHECKING:
    from typing import Any


def _inline_hydrogen_basis(
    name: str, exponents: tuple[str, ...], *, representation: str = "spherical"
) -> BasisSet:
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


def _molecule_geometry(
    multiplicity: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    if multiplicity == 1:
        coordinates = np.array(
            [(0.1, -0.2, -0.68), (0.4, 0.15, 0.78)], dtype=np.float64
        )
        direction = np.array(
            [(-0.05, 0.11, -0.20), (0.10, -0.24, 0.31)], dtype=np.float64
        )
    else:
        # Three hydrogens (2 alpha, 1 beta) keep both UKS spin channels occupied.
        coordinates = np.array(
            [(0.1, -0.2, -1.2), (0.3, 0.15, 0.1), (-0.2, 0.35, 1.45)],
            dtype=np.float64,
        )
        direction = np.array(
            [(-0.05, 0.11, -0.15), (0.08, -0.18, 0.12), (-0.03, 0.07, 0.09)],
            dtype=np.float64,
        )
    atoms = [("H", tuple(float(v) for v in row)) for row in coordinates]
    return coordinates, direction, atoms


def _central_difference_directional_force(
    batch: Any,
    coordinates: np.ndarray,
    direction: np.ndarray,
    *,
    step: float = 2e-4,
) -> float:
    high, low = (
        batch.execute(
            [coordinates + sign * step * direction],
            properties=("energy",),
            strict=True,
        )
        .items[0]
        .energy
        for sign in (1.0, -1.0)
    )
    return float(-(high - low) / (2.0 * step))


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    (
        ("libxc:LDA_C_VWN", 0, 1),
        ("libxc:GGA_X_APBE", 0, 1),
        ("libxc:MGGA_X_R2SCAN", 0, 1),
        ("libxc-uks:GGA_X_APBE", 0, 2),
        ("libxc-rks:R2SCAN0", 0, 1),
    ),
)
@pytest.mark.parametrize(
    ("exponents", "representation", "density_fitting"),
    (
        pytest.param(("1.3", "0.8", "0.55"), "cartesian", "none", id="direct-cart-spd"),
        pytest.param(
            ("1.3", "0.8", "0.55", "0.4"), "spherical", "none", id="direct-sph-spdf"
        ),
        pytest.param(
            ("1.3", "0.8", "0.55", "0.4"), "cartesian", "cpu", id="df-cart-spdf"
        ),
        pytest.param(
            ("1.3", "0.8", "0.55", "0.4"), "spherical", "cpu", id="df-sph-spdf"
        ),
    ),
)
def test_automatic_libxc_cpu_high_angular_and_df_forces_match_finite_difference(
    method: str,
    charge: int,
    multiplicity: int,
    exponents: tuple[str, ...],
    representation: str,
    density_fitting: str,
) -> None:
    """Automatic Libxc CPU forces cover Direct and DF through f shells."""
    basis = _inline_hydrogen_basis(
        "libxc-cpu-basis", exponents, representation=representation
    )
    auxiliary = (
        _inline_hydrogen_basis(
            "libxc-cpu-aux",
            ("1.6", "1.0", "0.65", "0.45"),
            representation=representation,
        )
        if density_fitting == "cpu"
        else None
    )
    coordinates, direction, atoms = _molecule_geometry(multiplicity)
    calculator = Calculator(
        method=method,
        basis=basis,
        basis_representation=representation,
        device="cpu",
        density_fitting=density_fitting,
        auxiliary_basis=auxiliary,
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    assert calculator.capabilities.supported_properties == frozenset(
        ("energy", "forces")
    )
    assert calculator._default_properties() == frozenset(("energy",))

    with calculator.prepare_batch(
        [atoms],
        charges=[charge],
        multiplicities=[multiplicity],
        warm_start=False,
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        result = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert result.converged
        assert result.executed_backend == "cpu_reference"
        assert result.forces is not None
        assert np.all(np.isfinite(result.forces))
        expected_projection = _central_difference_directional_force(
            batch, coordinates, direction
        )
        assert float(np.sum(result.forces * direction)) == pytest.approx(
            expected_projection, abs=1e-6
        )


def test_automatic_libxc_cpu_f_shell_direct_matches_pyscf_oracle() -> None:
    """Verify automatic Libxc spherical f-shell energy and forces against PySCF/Libxc."""
    pytest.importorskip("pyscf")
    from pyscf import dft as pyscf_dft
    from pyscf import gto

    basis = _inline_hydrogen_basis(
        "libxc-pyscf-sph-spdf",
        ("1.3", "0.8", "0.55", "0.4"),
        representation="spherical",
    )
    coordinates, _, atoms = _molecule_geometry(1)
    calculator = Calculator(
        method="libxc:GGA_X_APBE",
        basis=basis,
        basis_representation="spherical",
        device="cpu",
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    result = calculator.singlepoint(atoms, properties=("energy", "forces"))
    assert result.converged and result.forces is not None

    # Build the matching PySCF molecule and grid spec for an independent oracle check.
    pyscf_basis = {
        "H": [
            [angular, [float(exponent), 1.0]]
            for angular, exponent in enumerate(("1.3", "0.8", "0.55", "0.4"))
        ]
    }
    mol = gto.M(
        atom=[("H", tuple(float(v) for v in row)) for row in coordinates],
        unit="Bohr",
        basis=pyscf_basis,
        cart=False,
        verbose=0,
    )
    mf = pyscf_dft.RKS(mol)
    mf.xc = "GGA_X_APBE,"
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.grids.level = 3
    mf.kernel()
    assert mf.converged
    grad = mf.nuc_grad_method().kernel()
    # Grid quadrature defaults differ slightly between GenerativeQC and PySCF level 3,
    # so this checks chemical-scale independent parity while finite differences above
    # verify exact analytic consistency to 1e-6 Ha/Bohr.
    assert result.energy == pytest.approx(mf.e_tot, abs=1e-4)
    np.testing.assert_allclose(result.forces, -grad, atol=2e-4, rtol=0)


@pytest.mark.parametrize("packaged_force", (False, True))
def test_automatic_libxc_cuda_df_capability_follows_packaged_force_model(
    packaged_force: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA DF force capability follows native stationary model discovery."""
    observed: list[dict[str, Any]] = []

    def fake_available(*arguments: Any, **keywords: Any) -> bool:
        observed.append(dict(keywords))
        return packaged_force

    monkeypatch.setattr(
        "generativeqc.resources_ks.native_cuda_stationary_model_available",
        fake_available,
    )
    calculator = Calculator(
        method="libxc:GGA_X_APBE",
        basis="sto-3g",
        device="cuda",
        density_fitting="cuda",
        auxiliary_basis="sto-3g",
    )
    assert calculator._automatic_libxc_name == "GGA_X_APBE"
    assert calculator.ks_options.scf_domain == AUTOMATIC_SCF_DOMAIN
    assert observed and observed[0]["fitted"] is not None
    assert calculator.capabilities.supported_properties == frozenset(
        ("energy", "forces") if packaged_force else ("energy",)
    )
    assert calculator._default_properties() == frozenset(("energy",))


@pytest.mark.skipif(
    not os.environ.get("GENERATIVEQC_TEST_AUTOMATIC_CUDA_FORCES"),
    reason="requires an explicitly allocated Slurm CUDA device and CUDA AOT build",
)
@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    (
        ("libxc:LDA_C_VWN", 0, 1),
        ("libxc:GGA_X_APBE", 0, 1),
        ("libxc:MGGA_X_R2SCAN", 0, 1),
        ("libxc-uks:GGA_X_APBE", 0, 2),
        ("libxc-rks:R2SCAN0", 0, 1),
    ),
)
@pytest.mark.parametrize(
    ("exponents", "representation", "density_fitting"),
    (
        pytest.param(("1.3", "0.8", "0.55"), "cartesian", "none", id="direct-cart-spd"),
        pytest.param(("1.3", "0.8", "0.55"), "spherical", "none", id="direct-sph-spd"),
        pytest.param(
            ("1.3", "0.8", "0.55", "0.4"), "spherical", "none", id="direct-sph-spdf"
        ),
        pytest.param(
            ("1.3", "0.8", "0.55", "0.4"), "cartesian", "cuda", id="df-cart-spdf"
        ),
        pytest.param(
            ("1.3", "0.8", "0.55", "0.4"), "spherical", "cuda", id="df-sph-spdf"
        ),
    ),
)
def test_automatic_libxc_cuda_high_angular_and_df_forces_match_cpu_and_fd(
    method: str,
    charge: int,
    multiplicity: int,
    exponents: tuple[str, ...],
    representation: str,
    density_fitting: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real-GPU automatic Libxc Direct (d, sph f) and DF (cart/sph f) forces."""
    basis = _inline_hydrogen_basis(
        "libxc-cuda-basis", exponents, representation=representation
    )
    auxiliary = (
        _inline_hydrogen_basis(
            "libxc-cuda-aux",
            ("1.6", "1.0", "0.65", "0.45"),
            representation=representation,
        )
        if density_fitting == "cuda"
        else None
    )
    coordinates, direction, atoms = _molecule_geometry(multiplicity)
    cuda_calc = Calculator(
        method=method,
        basis=basis,
        basis_representation=representation,
        device="cuda",
        density_fitting=density_fitting,
        auxiliary_basis=auxiliary,
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    cpu_library = os.environ.get("GENERATIVEQC_TEST_CPU_LIBRARY")
    with cuda_calc.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=False
    ) as cuda_batch:
        assert cuda_batch._native_dft_force_eligible(0)
        gpu_res = cuda_batch.execute(
            properties=("energy", "forces"), strict=True
        ).items[0]
        assert gpu_res.converged and gpu_res.executed_backend == "cuda"
        receipt = read_automatic_artifact_diagnostic(cuda_batch)
        assert receipt["force_completed"]
        fd_proj = _central_difference_directional_force(
            cuda_batch, coordinates, direction
        )
        assert float(np.sum(gpu_res.forces * direction)) == pytest.approx(
            fd_proj, abs=1e-6
        )
        with monkeypatch.context() as environment:
            if cpu_library is not None:
                environment.setenv("GENERATIVEQC_LIBRARY", cpu_library)
            cpu_calc = Calculator(
                method=method,
                basis=basis,
                basis_representation=representation,
                device="cpu",
                density_fitting="cpu" if density_fitting == "cuda" else "none",
                auxiliary_basis=auxiliary,
                energy_tolerance=1e-12,
                density_tolerance=1e-9,
                max_iterations=240,
            )
            with cpu_calc.prepare_batch(
                [atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                warm_start=False,
            ) as cpu_batch:
                cpu_res = cpu_batch.execute(
                    properties=("energy", "forces"), strict=True
                ).items[0]
                assert cpu_res.converged and cpu_res.executed_backend == "cpu_reference"
                assert gpu_res.energy == pytest.approx(cpu_res.energy, abs=5e-9)
                np.testing.assert_allclose(
                    gpu_res.forces, cpu_res.forces, atol=2e-7, rtol=0
                )


@pytest.mark.skipif(
    not os.environ.get("GENERATIVEQC_TEST_AUTOMATIC_CUDA_FORCES"),
    reason="requires an explicitly allocated Slurm CUDA device and CUDA AOT build",
)
def test_automatic_libxc_cuda_negative_boundaries_fail_closed() -> None:
    """g-shell Direct (l=4) and threshold-boundary DF metrics remain rejected."""
    from math import erf, pi, sqrt

    coordinates, _, atoms = _molecule_geometry(1)
    g_shell_basis = _inline_hydrogen_basis(
        "libxc-cuda-sph-spdfg",
        ("1.3", "0.8", "0.55", "0.4", "0.3"),
        representation="spherical",
    )
    direct_g = Calculator(
        method="libxc:GGA_X_APBE",
        basis=g_shell_basis,
        basis_representation="spherical",
        device="cuda",
    )
    with (
        direct_g.prepare_batch([atoms]) as batch,
        pytest.raises(NotImplementedError, match="automatic CUDA forces"),
    ):
        batch.execute(properties=("energy", "forces"), strict=True)

    # Place the auxiliary metric's smaller eigenvalue directly on the fixed
    # cutoff boundary: energy still converges, while analytic forces must fail closed.
    alpha = 1.2
    distance = float(np.linalg.norm(coordinates[1] - coordinates[0]))
    t = 0.5 * alpha * distance * distance
    f0 = 0.5 * sqrt(pi / t) * erf(sqrt(t))
    cutoff = (1.0 - f0) / (1.0 + f0)
    boundary_aux = _inline_hydrogen_basis(
        "libxc-df-boundary-aux", ("1.2",), representation="cartesian"
    )
    bad_metric_df = Calculator(
        method="libxc:GGA_X_APBE",
        basis="sto-3g",
        device="cuda",
        density_fitting="cuda",
        auxiliary_basis=boundary_aux,
        density_fitting_relative_threshold=cutoff,
    )
    with bad_metric_df.prepare_batch([atoms], warm_start=False) as batch:
        assert not batch._native_dft_force_eligible(0)
        energy_only = batch.execute(properties=("energy",), strict=True).items[0]
        assert energy_only.converged and energy_only.executed_backend == "cuda"
        with pytest.raises(NotImplementedError, match="automatic CUDA forces"):
            batch.execute(properties=("energy", "forces"), strict=True)
