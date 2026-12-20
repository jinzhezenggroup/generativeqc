"""CPU/mock unit tests and real-GPU Slurm qualification for CUDA stable_singlepoint.

CPU/mock tests run unconditionally in standard CPU CI to cover CUDA preflight
admission, out-of-scope fail-closed gates, CUDA XC response adapter contracts,
and production B3LYP/PBE0 response parity (including empty minority spin).

Real-GPU tests require ``GENERATIVEQC_RESOURCE_CUDA_TEST=1`` under a Slurm
allocation and validate all three acceptance criteria of Issue #3785 on real
CUDA hardware against both CPU ``stable_singlepoint`` and independent PySCF.
"""

from __future__ import annotations

import builtins
import os
import typing
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions
from generativeqc._spin_root_native import (
    _NativeCudaSpinXCKernel,
    _NativeSpinModel,
    _ProductionB3lypSpinXCKernel,
)
from generativeqc._spin_root_workflow import _preflight
from generativeqc.spin_roots import SpinRootPolicy, SpinRootUnqualified
from generativeqc_compiler.dft import NativeAO
from scipy.linalg import expm

GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
H2_STRETCHED = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 4.0))]
H2_PLUS = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.0))]
OH_RADICAL = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.83))]
H2O_CATION = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43, 1.11)),
    ("H", (0.0, -1.43, 1.11)),
]
CH2_TRIPLET = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.89, 0.78)),
    ("H", (0.0, -1.89, 0.78)),
]

_CUDA_GPU_REQUIRED = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly Slurm-allocated GPU (GENERATIVEQC_RESOURCE_CUDA_TEST=1)",
)


def _require_slurm_gpu() -> None:
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID"), (
        "real GPU tests require a Slurm/LSF scheduler allocation"
    )


def _make_calculator(
    method: str,
    *,
    device: str = "cuda",
    basis: str = "sto-3g",
    grid: GridSpec = GRID,
    **extra: typing.Any,
) -> Calculator:
    kwargs: dict[str, typing.Any] = {
        "basis": basis,
        "device": device,
        "max_iterations": 200,
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-11,
        "initial_guess": None,
    }
    if method.endswith(("-uks", "-rks")) or method == "wb97m-v":
        kwargs["ks_options"] = KsOptions(grid=grid)
    if method == "ump2":
        kwargs["screening_tolerance"] = 0.0
    kwargs.update(extra)
    return Calculator(method, **kwargs)


def _execute_no_oracle(
    calc: Calculator,
    atoms: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: typing.Any,
) -> typing.Any:
    """Run stable_singlepoint while forbidding any PySCF/oracle import."""
    original = builtins.__import__

    def guarded(name: typing.Any, *args: typing.Any, **kw: typing.Any) -> typing.Any:
        if name == "pyscf" or name.startswith(
            ("pyscf.", "tools.generativeqc_response")
        ):
            raise AssertionError(
                "production stable_singlepoint imported an independent oracle"
            )
        return original(name, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", guarded)
        return calc.stable_singlepoint(atoms, **kwargs)


def _finite_difference_hessian_action(
    model: _NativeSpinModel, vector: np.ndarray, *, step: float = 1.0e-6
) -> np.ndarray:
    """Central finite difference of moving-frame orbital gradients at fixed geometry."""
    ref = model.reference
    n = ref.overlap.shape[0]
    counts = ref.occupied
    sizes = [occ * (n - occ) for occ in counts]
    blocks = np.split(vector, (sizes[0],))
    grads = []
    for sign in (1.0, -1.0):
        c_rot = []
        d_rot = []
        for cs, occ, block in zip(ref.coefficients, counts, blocks, strict=True):
            generator = np.zeros((n, n), dtype=np.float64)
            generator[:occ, occ:] = block.reshape(occ, n - occ)
            generator[occ:, :occ] = -generator[:occ, occ:].T
            rotated = cs @ expm(-sign * step * generator)
            c_rot.append(rotated)
            d_rot.append(rotated[:, :occ] @ rotated[:, :occ].T)
        evaluated = model.evaluate(np.asarray(d_rot))
        grads.append(
            np.concatenate(
                [
                    (
                        2.0 * rotated[:, :occ].T @ evaluated.fock[s] @ rotated[:, occ:]
                    ).ravel()
                    for s, (rotated, occ) in enumerate(zip(c_rot, counts, strict=True))
                ]
            )
        )
    return (grads[0] - grads[1]) / (2.0 * step)


def _pyscf_independent_reference(
    basis: NativeAO,
    root: typing.Any,
    method: str,
    model: _NativeSpinModel | None,
) -> tuple[typing.Any, np.ndarray, bool]:
    """Build matched PySCF UHF/UKS/UMP2 reference, stability flag, and full Hessian spectrum."""
    pyscf = pytest.importorskip("pyscf")
    assert pyscf.__version__ == "2.14.0"
    from pyscf import dft, gto, lib, scf
    from pyscf.data.elements import ELEMENTS

    lib.num_threads(1)
    labels = [f"{ELEMENTS[a.atomic_number]}{i}" for i, a in enumerate(basis.atoms)]
    shells: dict[str, list[typing.Any]] = {label: [] for label in labels}
    for shell in basis.shells:
        shells[labels[shell.atom_index]].append(
            [
                shell.angular_momentum,
                *[(p.exponent, p.coefficient) for p in shell.primitives],
            ]
        )
    mol = gto.M(
        atom=[
            (label, a.position) for label, a in zip(labels, basis.atoms, strict=True)
        ],
        basis=shells,
        charge=basis.charge,
        spin=basis.multiplicity - 1,
        unit="Bohr",
        cart=basis.representation == "cartesian",
        verbose=0,
    )
    if method.endswith("-uks"):
        xc_map = {
            "lda-uks": "LDA_X,LDA_C_PW",
            "pbe-uks": "PBE",
            "pbe0-uks": "0.75*GGA_X_PBE+0.25*HF,GGA_C_PBE",
            "b3lyp-uks": (
                "0.08*LDA_X+0.72*GGA_X_B88+0.19*LDA_C_VWN_RPA+0.81*GGA_C_LYP+0.2*HF"
            ),
        }
        mf: typing.Any = dft.UKS(mol, xc=xc_map[method])
        assert model is not None
        mf.grids.coords = np.array(model.state.grid.points, copy=True)
        mf.grids.weights = np.array(model.state.grid.weights, copy=True)
        mf.grids.build = lambda *args, **kwargs: mf.grids
        mf.small_rho_cutoff = 0
    else:
        mf = scf.UHF(mol)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel(dm0=np.array(root.reference.density))
    assert mf.converged

    _, _, stable_internal, _ = mf.stability(
        internal=True, external=False, return_status=True
    )

    c = root.reference.coefficients
    eps = root.reference.orbital_energies
    counts = root.reference.occupied
    n = c.shape[1]
    sizes = [occ * (n - occ) for occ in counts]
    action = mf.gen_response(hermi=1)

    def apply(vector: np.ndarray) -> np.ndarray:
        blocks = np.split(vector, (sizes[0],))
        densities = []
        for cs, occ, x in zip(c, counts, blocks, strict=True):
            co, cv = cs[:, :occ], cs[:, occ:]
            delta = co @ x.reshape(occ, n - occ) @ cv.T
            densities.append(delta + delta.T)
        potentials = action(np.asarray(densities))
        return 2.0 * np.concatenate(
            [
                (
                    (e[occ:][None, :] - e[:occ][:, None]) * x.reshape(occ, n - occ)
                    + cs[:, :occ].T @ v @ cs[:, occ:]
                ).ravel()
                for cs, e, occ, x, v in zip(
                    c, eps, counts, blocks, potentials, strict=True
                )
            ]
        )

    dim = sum(sizes)
    if dim:
        eye = np.eye(dim)
        matrix = np.column_stack([apply(col) for col in eye])
        np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=3e-9)
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    else:
        eigenvalues = np.empty(0, dtype=np.float64)
    return mf, eigenvalues, bool(stable_internal)


# ---------------------------------------------------------------------------
# CPU / mock unit tests (run in standard CPU CI without GPU hardware)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    ["uhf", "ump2", "lda-uks", "pbe-uks", "pbe0-uks", "b3lyp-uks"],
)
def test_cuda_preflight_admits_supported_direct_methods(method: str) -> None:
    """Preflight admits all-electron FP64 Direct exact J/K CUDA calculators."""
    calc = _make_calculator(method, device="cuda")
    atoms = tuple(Atom.from_value(atom) for atom in H2_STRETCHED)
    shells, occupied, identity = _preflight(calc, atoms, 0, 1, SpinRootPolicy())
    assert shells
    assert occupied == (1, 1)
    assert isinstance(identity, str) and identity


@pytest.mark.parametrize(
    "method,extra",
    [
        ("rhf", {}),
        ("pbe-rks", {}),
        ("r2scan-uks", {}),
        ("cam-b3lyp-uks", {}),
        ("wb97m-v-uks", {}),
        ("wb97x-v-uks", {}),
        ("b2plyp-uks", {}),
        ("blyp-uks", {}),
        ("pbe-d4-uks", {}),
        ("b3lyp-d3(bj)-uks", {}),
        ("uhf", {"density_fitting": "cpu", "auxiliary_basis": "def2-universal-jkfit"}),
        (
            "pbe-uks",
            {"density_fitting": "cuda", "auxiliary_basis": "def2-universal-jkfit"},
        ),
        ("uhf", {"precision": "auto"}),
        ("uhf", {"screening_tolerance": 1e-8}),
        (
            "pbe0-uks",
            {
                "density_fitting": "cuda",
                "auxiliary_basis": "def2-universal-jkfit",
                "ks_options": KsOptions(grid=GRID, exchange_provider="cosx-v1"),
            },
        ),
    ],
)
def test_cuda_preflight_rejects_out_of_scope_methods_before_scf(
    method: str, extra: dict[str, typing.Any]
) -> None:
    """Out-of-scope methods and modes fail closed with SpinRootUnqualified before SCF."""
    calc = _make_calculator(method, device="cuda", **extra)
    with pytest.raises(SpinRootUnqualified):
        calc.stable_singlepoint(H2_STRETCHED, properties=("energy",))


def test_cuda_preflight_rejects_ecp_basis_before_scf() -> None:
    """ECP systems fail closed with SpinRootUnqualified on CUDA before SCF."""
    from test_ecp import fixture

    atoms, ecp_basis, _ = fixture(representation="cartesian")
    calc = _make_calculator("pbe-uks", device="cuda", basis=ecp_basis)
    with pytest.raises(SpinRootUnqualified, match="ECP"):
        calc.stable_singlepoint(atoms, properties=("energy",))


def test_native_cuda_spin_xc_kernel_adapter_contract() -> None:
    """_NativeCudaSpinXCKernel preserves both spin channels and enforces live leases."""
    closed = {"cuda": False, "snapshot": False}
    seen_directions: list[np.ndarray] = []

    class FakeCudaPlan:
        identity = "fake-cuda-xc-plan/v1"

        def _ensure_open(self) -> None:
            if closed["cuda"]:
                raise RuntimeError("native CUDA XC response owner is closed")

        def apply(self, direction: np.ndarray) -> np.ndarray:
            self._ensure_open()
            seen_directions.append(np.array(direction, copy=True))
            # Distinct spin coupling verifies alpha and beta are never averaged.
            out = np.empty_like(direction)
            out[0] = 2.0 * direction[0] + 0.5 * direction[1]
            out[1] = 0.5 * direction[0] + 3.0 * direction[1]
            return out

        def close(self) -> None:
            closed["cuda"] = True

    class FakeSnapshot:
        def check_current(self) -> None:
            if closed["snapshot"]:
                raise ValueError("stale snapshot")

        def prepare_cuda_response(
            self, *, tile_points: int, budget_bytes: int
        ) -> FakeCudaPlan:
            assert tile_points == 128
            assert budget_bytes > 0
            return FakeCudaPlan()

    fake_state = SimpleNamespace(
        _source=FakeSnapshot(),
        grid=SimpleNamespace(identity="grid-id"),
    )
    fake_spec = SimpleNamespace(identity="func-id")
    fake_basis = SimpleNamespace(nao=2, _handle=1)

    kernel = _NativeCudaSpinXCKernel(
        fake_state,  # type: ignore[arg-type]
        fake_spec,
        fake_basis,  # type: ignore[arg-type]
        tile_points=128,
        device_budget_bytes=128 << 20,
    )
    kernel.validate_current()
    delta = np.array(
        [[[1.0, 0.2], [0.2, -0.3]], [[-0.4, 0.1], [0.1, 0.7]]], dtype=np.float64
    )
    result = kernel.apply_spin(delta)
    assert len(seen_directions) == 1
    np.testing.assert_array_equal(seen_directions[0], delta)
    np.testing.assert_allclose(result[0], 2.0 * delta[0] + 0.5 * delta[1])
    np.testing.assert_allclose(result[1], 0.5 * delta[0] + 3.0 * delta[1])

    fake_basis._handle = 0
    with pytest.raises(SpinRootUnqualified, match="closed"):
        kernel.apply_spin(delta)
    fake_basis._handle = 1

    closed["snapshot"] = True
    with pytest.raises(ValueError, match="stale"):
        kernel.apply_spin(delta)
    closed["snapshot"] = False

    kernel.close()
    assert closed["cuda"]
    with pytest.raises(RuntimeError, match="closed"):
        kernel.validate_current()


def test_cuda_model_rejects_silent_cpu_scf_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a CUDA calculator's batch reports CPU execution, _NativeSpinModel fails closed."""
    calc = _make_calculator("uhf", device="cuda")

    class FakeBatch:
        def __init__(self) -> None:
            self.closed = False

        def execute(self, *, strict: bool, properties: typing.Any) -> typing.Any:
            del strict, properties
            return SimpleNamespace(
                items=(
                    SimpleNamespace(
                        succeeded=True,
                        converged=True,
                        executed_backend="cpu",
                        warm_start_used=False,
                        warm_start_fallback=False,
                    ),
                )
            )

        def close(self) -> None:
            self.closed = True

    fake_batch = FakeBatch()
    monkeypatch.setattr(calc, "prepare_batch", lambda *args, **kwargs: fake_batch)
    with (
        NativeAO(H2_STRETCHED, basis="sto-3g") as basis,
        pytest.raises(SpinRootUnqualified, match="executed on 'cpu', expected 'cuda'"),
    ):
        _NativeSpinModel(
            calc,
            basis,
            "cuda-fallback-guard",
            charge=0,
            multiplicity=1,
            properties=("energy",),
            policy=SpinRootPolicy(),
        )
    assert fake_batch.closed


@pytest.mark.parametrize("method", ["pbe0-uks", "b3lyp-uks"])
@pytest.mark.parametrize(
    "atoms,charge,multiplicity",
    [
        (H2_STRETCHED, 0, 1),
        (OH_RADICAL, 0, 2),
        (H2_PLUS, 1, 2),
    ],
)
def test_cpu_global_hybrid_hessian_matches_finite_difference_including_empty_beta(
    method: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    multiplicity: int,
) -> None:
    """Verify PBE0/B3LYP production XC response matches FD gradients, including H2+ (n_beta=0)."""
    calc = _make_calculator(method, device="cpu")
    with NativeAO(
        atoms, basis="sto-3g", charge=charge, multiplicity=multiplicity
    ) as basis:
        model = _NativeSpinModel(
            calc,
            basis,
            f"cpu-fd-{method}",
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy",),
            policy=SpinRootPolicy(),
        )
        try:
            expected_xc = (
                "cpu-native-point" if method == "pbe0-uks" else "production-b3lyp-grid"
            )
            assert model.xc_response_backend == expected_xc
            dim = model.operator.dimension
            v = np.random.default_rng(19).normal(size=dim)
            v /= np.linalg.norm(v)
            hv_analytic = 2.0 * model.operator.apply(v)
            hv_fd = _finite_difference_hessian_action(model, v)
            np.testing.assert_allclose(hv_analytic, hv_fd, rtol=1e-8, atol=1e-8)
        finally:
            model.close()


def test_b3lyp_production_kernel_rejects_off_subspace_zero_spin_direction() -> None:
    """A nonzero direction at zero spin density fails closed rather than dividing by zero."""
    calc = _make_calculator("b3lyp-uks", device="cpu")
    with NativeAO(H2_PLUS, basis="sto-3g", charge=1, multiplicity=2) as basis:
        model = _NativeSpinModel(
            calc,
            basis,
            "b3lyp-off-subspace",
            charge=1,
            multiplicity=2,
            properties=("energy",),
            policy=SpinRootPolicy(),
        )
        try:
            kernel = model.kernel.kernel
            assert isinstance(kernel, _ProductionB3lypSpinXCKernel)
            # Perturb the empty beta spin density directly: violates zero-spin tangent subspace.
            bad_delta = np.zeros((2, basis.nao, basis.nao), dtype=np.float64)
            bad_delta[1] = np.eye(basis.nao)
            with pytest.raises(SpinRootUnqualified, match="zero-spin tangent subspace"):
                kernel.apply_spin(bad_delta)
        finally:
            model.close()


# ---------------------------------------------------------------------------
# Real-GPU RTX 5090 Slurm qualification tests (Issue #3785 Acceptance Criteria)
# ---------------------------------------------------------------------------


@_CUDA_GPU_REQUIRED
@pytest.mark.parametrize(
    "method,expected_xc_backend",
    [
        ("uhf", "none"),
        ("lda-uks", "cuda"),
        ("pbe-uks", "cuda"),
        ("pbe0-uks", "cuda"),
        ("b3lyp-uks", "production-b3lyp-grid"),
    ],
)
@pytest.mark.parametrize(
    "atoms,charge,multiplicity",
    [
        (H2_STRETCHED, 0, 1),
        (OH_RADICAL, 0, 2),
        (H2_PLUS, 1, 2),
    ],
)
def test_cuda_orbital_hessian_matches_finite_difference_gradients(
    method: str,
    expected_xc_backend: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    multiplicity: int,
) -> None:
    """AC1: CUDA orbital-Hessian vector products agree with FD orbital gradients."""
    _require_slurm_gpu()
    calc = _make_calculator(method, device="cuda")
    with NativeAO(
        atoms, basis="sto-3g", charge=charge, multiplicity=multiplicity
    ) as basis:
        model = _NativeSpinModel(
            calc,
            basis,
            f"cuda-ac1-{method}",
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy",),
            policy=SpinRootPolicy(),
        )
        try:
            assert model.item.executed_backend == "cuda"
            assert model.plan.diagnostics["backend"] == "cuda"
            assert model.xc_response_backend == expected_xc_backend
            dim = model.operator.dimension
            v = np.random.default_rng(3785).normal(size=dim)
            v /= np.linalg.norm(v)
            hv_analytic = 2.0 * model.operator.apply(v)
            hv_fd = _finite_difference_hessian_action(model, v)
            np.testing.assert_allclose(hv_analytic, hv_fd, rtol=1e-8, atol=1e-8)
        finally:
            model.close()


@_CUDA_GPU_REQUIRED
@pytest.mark.parametrize(
    "method",
    ["uhf", "ump2", "lda-uks", "pbe-uks", "pbe0-uks", "b3lyp-uks"],
)
@pytest.mark.parametrize(
    "case_name,atoms,charge,multiplicity,expect_unstable",
    [
        ("h2o_cation_doublet_stable", H2O_CATION, 1, 2, False),
        ("ch2_triplet_stable", CH2_TRIPLET, 0, 3, False),
        ("h2_stretched_unstable", H2_STRETCHED, 0, 1, True),
    ],
)
def test_cuda_stable_and_unstable_roots_match_cpu_and_pyscf(
    method: str,
    case_name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    multiplicity: int,
    expect_unstable: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: CUDA eigenpairs, stability flags, and reconverged energies match CPU and PySCF."""
    _require_slurm_gpu()
    del case_name
    cuda_calc = _make_calculator(method, device="cuda")
    cpu_calc = _make_calculator(method, device="cpu")

    cuda_root = _execute_no_oracle(
        cuda_calc,
        atoms,
        monkeypatch,
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy",),
    )
    cpu_root = _execute_no_oracle(
        cpu_calc,
        atoms,
        monkeypatch,
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy",),
    )

    assert cuda_root.diagnostics["backend"] == "cuda"
    assert cuda_root.diagnostics["fock_backend"] == "cuda"
    assert cuda_root.diagnostics["domain"] == "complete real internal CUDA OV"
    assert cuda_root.diagnostics["status"] == "STABLE"
    assert cuda_root.initial_status == ("UNSTABLE" if expect_unstable else "STABLE")
    assert cuda_root.recovered is expect_unstable

    # Match CPU stable_singlepoint across all published quantities.
    assert cuda_root.initial_status == cpu_root.initial_status
    assert cuda_root.recovered == cpu_root.recovered
    assert cuda_root.diagnostics["status"] == cpu_root.diagnostics["status"]
    np.testing.assert_allclose(cuda_root.energy, cpu_root.energy, rtol=0, atol=2e-8)
    np.testing.assert_allclose(
        cuda_root.reference.energy, cpu_root.reference.energy, rtol=0, atol=2e-8
    )
    np.testing.assert_allclose(
        cuda_root.eigenvalues, cpu_root.eigenvalues, rtol=2e-7, atol=2e-7
    )
    np.testing.assert_allclose(
        cuda_root.spin_squared, cpu_root.spin_squared, rtol=0, atol=2e-7
    )

    if expect_unstable:
        assert (
            cuda_root.reference.energy
            < cuda_root.diagnostics["native_scf_calls"][0]["energy"] - 1e-3
        )
        assert cuda_root.diagnostics["distinct_roots"] == 1
        assert cuda_root.diagnostics["equivalent_restarts"] > 0

    # Match independent PySCF reference with matched grid & response terms.
    with NativeAO(
        atoms, basis="sto-3g", charge=charge, multiplicity=multiplicity
    ) as basis:
        model = (
            _NativeSpinModel(
                cuda_calc,
                basis,
                cuda_root.reference.model_identity,
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy",),
                policy=SpinRootPolicy(),
                seed=cuda_root.reference.density,
                seed_energy=cuda_root.reference.energy,
            )
            if method.endswith("-uks")
            else None
        )
        try:
            mf, pyscf_evals, pyscf_stable = _pyscf_independent_reference(
                basis, cuda_root, method, model
            )
            assert pyscf_stable is True
            np.testing.assert_allclose(
                cuda_root.reference.energy, mf.e_tot, rtol=0, atol=3e-8
            )
            np.testing.assert_allclose(
                cuda_root.eigenvalues, pyscf_evals, rtol=3e-7, atol=3e-7
            )
            np.testing.assert_allclose(
                cuda_root.spin_squared, mf.spin_square()[0], rtol=0, atol=3e-7
            )
            if method == "ump2":
                from pyscf import mp

                ump2 = mp.UMP2(mf)
                ump2.kernel()
                np.testing.assert_allclose(
                    cuda_root.energy, ump2.e_tot, rtol=0, atol=3e-8
                )
        finally:
            if model is not None:
                model.close()


@_CUDA_GPU_REQUIRED
@pytest.mark.parametrize("method", ["uhf", "pbe-uks", "pbe0-uks", "b3lyp-uks"])
def test_cuda_geometry_continuation_and_seed_consumption(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Geometry continuation projects and consumes seeds cleanly on CUDA."""
    _require_slurm_gpu()
    calc = _make_calculator(method, device="cuda")
    first = _execute_no_oracle(calc, H2_STRETCHED, monkeypatch, properties=("energy",))
    assert first.recovered
    moved = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 4.02))]
    second = _execute_no_oracle(
        calc, moved, monkeypatch, previous=first, properties=("energy",)
    )
    assert second.diagnostics["backend"] == "cuda"
    assert second.diagnostics["fock_backend"] == "cuda"
    assert second.root_relation in ("same", "spin_equivalent")
    assert any(call["seed_consumed"] for call in second.diagnostics["native_scf_calls"])


@_CUDA_GPU_REQUIRED
@pytest.mark.parametrize(
    "method", ["uhf", "ump2", "lda-uks", "pbe-uks", "pbe0-uks", "b3lyp-uks"]
)
def test_cuda_unresolved_and_near_singular_solves_fail_closed(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC3: Unconverged, unstable(recover=False), unresolved, or near-singular CUDA solves fail closed."""
    _require_slurm_gpu()
    calc = _make_calculator(method, device="cuda")

    # 1. Check-only on unstable saddle refuses publication.
    with pytest.raises(SpinRootUnqualified, match="UNSTABLE"):
        calc.stable_singlepoint(
            H2_STRETCHED,
            properties=("energy",),
            policy=SpinRootPolicy(recover=False),
        )

    # 2. Action budget too small fails closed before native SCF.
    with pytest.raises(SpinRootUnqualified, match="before native SCF"):
        calc.stable_singlepoint(
            H2_STRETCHED,
            properties=("energy",),
            policy=SpinRootPolicy(maximum_actions=1),
        )

    # 3. Near-singular curvature (threshold exceeding lowest eigenvalue) fails closed.
    with pytest.raises(SpinRootUnqualified, match="NEAR_SINGULAR"):
        calc.stable_singlepoint(
            H2O_CATION,
            charge=1,
            multiplicity=2,
            properties=("energy",),
            policy=SpinRootPolicy(recover=False, curvature_tolerance=1e3),
        )

    # 3b. Physical SO(2) Goldstone zero-curvature mode in linear 2Pi OH radical fails closed.
    if method in ("uhf", "ump2"):
        with pytest.raises(SpinRootUnqualified, match="NEAR_SINGULAR"):
            calc.stable_singlepoint(
                OH_RADICAL,
                multiplicity=2,
                properties=("energy",),
                policy=SpinRootPolicy(),
            )

    # 4. Non-self-adjoint / unresolved operator action fails closed on CUDA.
    if method in ("uhf", "pbe-uks"):
        from generativeqc import _spin_root_native

        original_apply = _spin_root_native._BoundSpinOperator.apply

        def broken_action(self: typing.Any, vector: np.ndarray) -> np.ndarray:
            out = np.array(original_apply(self, vector), copy=True)
            if len(out) >= 2:
                out[0] += 1e-3 * vector[1]
            return out

        monkeypatch.setattr(
            _spin_root_native._BoundSpinOperator, "apply", broken_action
        )
        with pytest.raises(SpinRootUnqualified, match="non-self-adjoint"):
            calc.stable_singlepoint(
                H2_STRETCHED,
                properties=("energy",),
                policy=SpinRootPolicy(recover=False),
            )
