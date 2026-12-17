"""WB97X analytic Hessian qualification: XC f_xc AD, CPU Direct/DF, and CUDA Direct/DF."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import numpy as np
import pytest

BOHR_ANGSTROM = 0.529177210903


def _pyscf_basis(
    pyscf_mod: Any,
    elements: tuple[tuple[int, str], ...],
    name: str,
    pyscf_name: str,
    representation: str = "spherical",
) -> Any:
    """Build a GenerativeQC BasisSet directly from PySCF's installed basis tables."""
    from generativeqc import BasisProvenance, BasisSet, BasisShell, ElementBasis
    from generativeqc.profiles import canonical_hash
    from pyscf import gto

    raw = {symbol: gto.basis.load(pyscf_name, symbol) for _, symbol in elements}
    return BasisSet(
        name,
        tuple(
            ElementBasis(
                number,
                tuple(
                    BasisShell(
                        shell[0],
                        tuple(str(row[0]) for row in shell[1:]),
                        tuple(
                            tuple(str(value) for value in column)
                            for column in list(zip(*shell[1:], strict=True))[1:]
                        ),
                    )
                    for shell in raw[symbol]
                ),
            )
            for number, symbol in elements
        ),
        BasisProvenance(
            "PySCF installed basis",
            str(pyscf_mod.__version__),
            "Apache-2.0",
            canonical_hash(raw),
        ),
        representation=representation,
    )


def _pyscf_wb97x_hessian(
    atoms_bohr: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    basis: str,
    level: int,
    charge: int = 0,
    spin: int = 0,
    cart: bool = False,
    auxbasis: str | None = None,
) -> np.ndarray:
    """Compute an independent PySCF analytic wB97X Hessian (with grid response)."""
    from pyscf import dft, gto

    mol = gto.M(
        atom=[(symbol, xyz) for symbol, xyz in atoms_bohr],
        basis=basis,
        unit="Bohr",
        charge=charge,
        spin=spin,
        cart=cart,
        verbose=0,
    )
    mf = dft.UKS(mol, xc="wb97x") if spin else dft.RKS(mol, xc="wb97x")
    if auxbasis is not None:
        mf = mf.density_fit(auxbasis=auxbasis)
    mf.grids.level = level
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    hess = mf.Hessian()
    hess.grid_response = True
    hess.conv_tol = 1e-11
    raw = np.asarray(hess.kernel(), dtype=np.float64)
    natom = len(atoms_bohr)
    return raw.transpose(0, 2, 1, 3).reshape(3 * natom, 3 * natom)


def _pyscf_wb97x_fd_hessian(
    atoms_bohr: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    basis: str,
    level: int,
    charge: int = 0,
    spin: int = 0,
    cart: bool = False,
    auxbasis: str | None = None,
    step: float = 1e-4,
    columns: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Independent PySCF central-FD Hessian (or selected columns) of analytic gradients."""
    from pyscf import dft, gto

    natom = len(atoms_bohr)
    ndim = 3 * natom
    selected = tuple(range(ndim)) if columns is None else columns
    hess = np.zeros((ndim, len(selected)), dtype=np.float64)

    def grad_at(coords: list[tuple[str, tuple[float, float, float]]]) -> np.ndarray:
        mol = gto.M(
            atom=coords,
            basis=basis,
            unit="Bohr",
            charge=charge,
            spin=spin,
            cart=cart,
            verbose=0,
        )
        mf = dft.UKS(mol, xc="wb97x") if spin else dft.RKS(mol, xc="wb97x")
        if auxbasis is not None:
            mf = mf.density_fit(auxbasis=auxbasis)
        mf.grids.level = level
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-11
        mf.max_cycle = 150
        mf.kernel()
        assert mf.converged
        g = mf.nuc_grad_method()
        g.grid_response = True
        return np.asarray(g.kernel(), dtype=np.float64).reshape(-1)

    for out_idx, col in enumerate(selected):
        atom_idx, axis = divmod(col, 3)
        grads = []
        for sign in (-1.0, 1.0):
            displaced = [
                (
                    sym,
                    tuple(
                        coord + (sign * step if i == atom_idx and ax == axis else 0.0)
                        for ax, coord in enumerate(xyz)
                    ),
                )
                for i, (sym, xyz) in enumerate(atoms_bohr)
            ]
            grads.append(grad_at(displaced))
        hess[:, out_idx] = (grads[1] - grads[0]) / (2.0 * step)
    return hess


def _central_fd_from_forces(
    calc: Any,
    atoms_bohr: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    step: float = 1e-4,
    columns: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Central finite-difference Hessian (or selected columns) from analytic forces."""
    natom = len(atoms_bohr)
    ndim = 3 * natom
    selected = tuple(range(ndim)) if columns is None else columns
    hess = np.zeros((ndim, len(selected)), dtype=np.float64)
    for out_idx, col in enumerate(selected):
        atom_idx, axis = divmod(col, 3)
        grads = []
        for sign in (-1.0, 1.0):
            displaced = tuple(
                (
                    sym,
                    tuple(
                        coord + (sign * step if i == atom_idx and ax == axis else 0.0)
                        for ax, coord in enumerate(xyz)
                    ),
                )
                for i, (sym, xyz) in enumerate(atoms_bohr)
            )
            res = calc.singlepoint(
                displaced,
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy", "forces"),
            )
            assert res.converged and res.forces is not None
            grads.append(-np.asarray(res.forces, dtype=np.float64).reshape(-1))
        hess[:, out_idx] = (grads[1] - grads[0]) / (2.0 * step)
    return hess


def test_wb97x_xc_point_fxc_matches_fd_and_libxc() -> None:
    """Verify WB97X continued XC energy, v_xc, and f_xc action vs FD and PySCF Libxc."""
    from generativeqc_compiler.common.array_graph import evaluate_array_graph
    from generativeqc_compiler.xc.host_range_point import (
        build_wb97x_stationary_graph,
        emit_wb97x_stationary_point,
    )

    graph, roots, identity = build_wb97x_stationary_graph()
    assert len(roots) == 17 and len(identity) == 64

    val_src = emit_wb97x_stationary_point(
        with_action=False, qualifier="__device__ inline"
    )
    act_src = emit_wb97x_stationary_point(
        with_action=True, qualifier="__device__ inline"
    )
    assert "wb97x_stationary_value" in val_src
    assert "wb97x_stationary_action" in act_src

    names = ("ra", "rb", "ax", "ay", "az", "bx", "by", "bz")
    pts = np.array(
        [
            [0.25, 0.25, 0.1, -0.2, 0.05, 0.1, -0.2, 0.05],  # RKS interior
            [0.3, 0.1, 0.2, 0.0, -0.1, -0.05, 0.15, 0.02],  # UKS interior
            [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # flat gradient (sigma = 0)
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # vacuum
            [0.2, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],  # pure alpha spin
            [1.5e-18, 1.5e-18, 1e-19, 0.0, 0.0, 1e-19, 0.0, 0.0],  # activation band
            [1e-8, 1e-8, 1e-9, 0.0, 0.0, 1e-9, 0.0, 0.0],  # small density
        ],
        dtype=np.float64,
    )
    dirs = np.array(
        [
            [0.05, 0.05, -0.02, 0.03, 0.01, -0.02, 0.03, 0.01],
            [0.04, -0.02, 0.01, 0.02, -0.03, 0.02, -0.01, 0.01],
            [0.01, 0.01, 0.02, -0.01, 0.03, 0.02, -0.01, 0.03],
            [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            [0.01, 0.02, 0.03, 0.0, 0.0, 0.01, 0.0, 0.0],
            [1e-19, 1e-19, 1e-20, 0.0, 0.0, 1e-20, 0.0, 0.0],
            [1e-9, 1e-9, 1e-10, 0.0, 0.0, 1e-10, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    env = {f"host_{n}": pts[:, i] for i, n in enumerate(names)}
    env.update({f"dir_{n}": dirs[:, i] for i, n in enumerate(names)})
    vals = evaluate_array_graph(graph, roots, env)
    energy = np.asarray(vals[0], dtype=np.float64)
    potential = np.stack(vals[1:9], axis=1)
    action = np.stack(vals[9:17], axis=1)
    assert np.all(np.isfinite(energy))
    assert np.all(np.isfinite(potential))
    assert np.all(np.isfinite(action))
    assert energy[3] == 0.0
    assert np.all(potential[3] == 0.0)
    assert np.all(action[3] == 0.0)

    for idx in (0, 1, 2):
        h = 1e-6
        env_p = {
            f"host_{n}": np.array([pts[idx, i] + h * dirs[idx, i]])
            for i, n in enumerate(names)
        }
        env_m = {
            f"host_{n}": np.array([pts[idx, i] - h * dirs[idx, i]])
            for i, n in enumerate(names)
        }
        vp = np.array([v[0] for v in evaluate_array_graph(graph, roots[1:9], env_p)])
        vm = np.array([v[0] for v in evaluate_array_graph(graph, roots[1:9], env_m)])
        fd = (vp - vm) / (2.0 * h)
        np.testing.assert_allclose(action[idx], fd, atol=1e-9, rtol=1e-9)

    libxc = pytest.importorskip("pyscf.dft.libxc")
    for idx in (0, 1, 2):
        rho_a = np.array([[pts[idx, 0]], [pts[idx, 2]], [pts[idx, 3]], [pts[idx, 4]]])
        rho_b = np.array([[pts[idx, 1]], [pts[idx, 5]], [pts[idx, 6]], [pts[idx, 7]]])
        exc, vxc, fxc, _ = libxc.eval_xc("wb97x", (rho_a, rho_b), spin=1, deriv=2)
        e_ref = float(exc[0]) * (pts[idx, 0] + pts[idx, 1])
        assert abs(energy[idx] - e_ref) < 1e-14
        vrho, vsigma = vxc[0][0], vxc[1][0]
        ga, gb = pts[idx, 2:5], pts[idx, 5:8]
        v_ref = np.concatenate(
            (
                [vrho[0], vrho[1]],
                2 * vsigma[0] * ga + vsigma[1] * gb,
                2 * vsigma[2] * gb + vsigma[1] * ga,
            )
        )
        np.testing.assert_allclose(potential[idx], v_ref, atol=1e-14, rtol=1e-14)
        v2rho2, v2rhosigma, v2sigma2 = fxc[0][0], fxc[1][0], fxc[2][0]
        dra, drb = dirs[idx, 0], dirs[idx, 1]
        dga, dgb = dirs[idx, 2:5], dirs[idx, 5:8]
        ds = np.array(
            [
                2.0 * np.dot(ga, dga),
                np.dot(ga, dgb) + np.dot(dga, gb),
                2.0 * np.dot(gb, dgb),
            ]
        )
        dvrho_a = v2rho2[0] * dra + v2rho2[1] * drb + np.dot(v2rhosigma[0:3], ds)
        dvrho_b = v2rho2[1] * dra + v2rho2[2] * drb + np.dot(v2rhosigma[3:6], ds)
        dvsigma = np.array(
            [
                v2rhosigma[0] * dra
                + v2rhosigma[3] * drb
                + v2sigma2[0] * ds[0]
                + v2sigma2[1] * ds[1]
                + v2sigma2[2] * ds[2],
                v2rhosigma[1] * dra
                + v2rhosigma[4] * drb
                + v2sigma2[1] * ds[0]
                + v2sigma2[3] * ds[1]
                + v2sigma2[4] * ds[2],
                v2rhosigma[2] * dra
                + v2rhosigma[5] * drb
                + v2sigma2[2] * ds[0]
                + v2sigma2[4] * ds[1]
                + v2sigma2[5] * ds[2],
            ]
        )
        dv_ga = (
            2 * dvsigma[0] * ga
            + 2 * vsigma[0] * dga
            + dvsigma[1] * gb
            + vsigma[1] * dgb
        )
        dv_gb = (
            2 * dvsigma[2] * gb
            + 2 * vsigma[2] * dgb
            + dvsigma[1] * ga
            + vsigma[1] * dga
        )
        act_ref = np.concatenate(([dvrho_a, dvrho_b], dv_ga, dv_gb))
        np.testing.assert_allclose(action[idx], act_ref, atol=1e-13, rtol=1e-13)


def test_wb97x_eligibility_predicate() -> None:
    """Only canonical dispersion-free WB97X RKS/UKS passes WB97X Hessian admission."""
    from generativeqc.ks import wb97x_stationary_second_order_eligible
    from generativeqc_compiler.method import resolve_method

    assert wb97x_stationary_second_order_eligible(
        resolve_method("WB97X", spin="unpolarized")
    )
    assert wb97x_stationary_second_order_eligible(
        resolve_method("WB97X", spin="polarized")
    )
    for rejected in ("WB97M-V", "WB97X-D3", "WB97X-V", "PBE0", "CAM-B3LYP"):
        assert not wb97x_stationary_second_order_eligible(
            resolve_method(rejected, spin="unpolarized")
        )


def test_wb97x_public_capability_admission() -> None:
    """Verify public Calculator second-order capability admission for CPU and CUDA WB97X."""
    from generativeqc import Calculator, GridSpec, KsOptions

    # CPU Direct RKS/UKS and DF RKS are admitted.
    for method in ("wb97x-rks", "wb97x-uks"):
        calc = Calculator(
            method=method,
            basis="sto-3g",
            device="cpu",
            ks_options=KsOptions(grid=GridSpec.treutler(2)),
        )
        assert {"hvp", "hessian"} <= calc.capabilities.supported_second_order

    calc_cpu_df = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(2)),
    )
    assert {"hvp", "hessian"} <= calc_cpu_df.capabilities.supported_second_order

    # CUDA Direct RKS/UKS and spherical RKS DF are admitted when linked AOT Hessian is present;
    # CPU-only builds must fail closed with an empty second-order set.
    for method in ("wb97x-rks", "wb97x-uks"):
        calc_cuda = Calculator(
            method=method,
            basis="sto-3g",
            device="cuda",
            ks_options=KsOptions(grid=GridSpec.treutler(2)),
        )
        if calc_cuda._cuda_hessian_package_error is None:
            assert {"hvp", "hessian"} <= calc_cuda.capabilities.supported_second_order
        else:
            assert not calc_cuda.capabilities.supported_second_order

    calc_cuda_df = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        basis_representation="spherical",
        density_fitting="cuda",
        device="cuda",
        ks_options=KsOptions(grid=GridSpec.treutler(2)),
    )
    if calc_cuda_df._cuda_hessian_package_error is None:
        assert {"hvp", "hessian"} <= calc_cuda_df.capabilities.supported_second_order
    else:
        assert not calc_cuda_df.capabilities.supported_second_order

    # Non-Becke-3 partition order is refused for CUDA WB97X Hessian.
    calc_non_becke3 = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        device="cuda",
        ks_options=KsOptions(
            grid=replace(GridSpec.treutler(2), partition_iterations=2)
        ),
    )
    assert "hessian" not in calc_non_becke3.capabilities.supported_second_order


def test_cpu_wb97x_direct_rks_hessian_matches_fd_and_pyscf() -> None:
    """CPU Direct wB97X RKS (LiH/sto-3g Cartesian) matches FD (<1e-6) & PySCF."""
    pytest.importorskip("pyscf")
    from generativeqc import Calculator, GridSpec, KsOptions

    # Heteronuclear LiH / sto-3g (Cartesian s/p): exact FD parity & PySCF gradient FD parity.
    atoms_lih = (("Li", (0.0, 0.0, 0.0)), ("H", (0.05, 0.08, 3.05)))
    calc_lih = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(0)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    H_lih = np.asarray(
        calc_lih.hessian(
            atoms_lih, charge=0, multiplicity=1, grid_budget_bytes=512 << 20
        ).matrix,
        dtype=np.float64,
    )
    assert H_lih.shape == (6, 6)
    assert float(np.max(np.abs(H_lih - H_lih.T))) < 1e-10
    # Translational invariance: sum of force-constant blocks over atoms == 0.
    assert float(np.max(np.abs(H_lih.reshape(2, 3, 2, 3).sum(axis=0)))) < 1e-8
    H_lih_fd = _central_fd_from_forces(calc_lih, atoms_lih, step=1e-4)
    np.testing.assert_allclose(H_lih, H_lih_fd, atol=1e-6, rtol=0.0)
    # PySCF's own analytic Hessian omits atomic-radii grid-response terms on heteronuclear
    # molecules (~5e-3 error on LiH), whereas PySCF's gradient FD is exact to ~1e-8.
    H_lih_pyscf_fd = _pyscf_wb97x_fd_hessian(
        atoms_lih, basis="sto-3g", level=0, cart=True, step=1e-4
    )
    np.testing.assert_allclose(H_lih, H_lih_pyscf_fd, atol=5e-6, rtol=0.0)


@pytest.mark.ci_nightly
def test_cpu_wb97x_direct_rks_spherical_hessian_matches_fd_and_pyscf() -> None:
    """CPU Direct wB97X RKS (H2/def2-SVP spherical) matches FD (<1e-6) & PySCF."""
    pyscf = pytest.importorskip("pyscf")
    from generativeqc import Calculator, GridSpec, KsOptions

    # Homonuclear H2 / def2-SVP (spherical s/p): matches FD (<1e-6) and PySCF gradient FD.
    atoms_h2 = (("H", (0.0, 0.0, 0.0)), ("H", (0.04, -0.03, 1.42)))
    basis_svp = _pyscf_basis(pyscf, ((1, "H"),), "def2-SVP", "def2-svp", "spherical")
    calc_svp = Calculator(
        method="wb97x-rks",
        basis=basis_svp,
        basis_representation="spherical",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(0)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    H_svp = np.asarray(
        calc_svp.hessian(
            atoms_h2, charge=0, multiplicity=1, grid_budget_bytes=512 << 20
        ).matrix,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(H_svp - H_svp.T))) < 1e-10
    H_svp_fd = _central_fd_from_forces(calc_svp, atoms_h2, step=1e-4)
    np.testing.assert_allclose(H_svp, H_svp_fd, atol=1e-6, rtol=0.0)
    H_svp_pyscf_fd = _pyscf_wb97x_fd_hessian(
        atoms_h2, basis="def2-svp", level=0, cart=False, step=1e-4
    )
    np.testing.assert_allclose(H_svp, H_svp_pyscf_fd, atol=5e-6, rtol=0.0)


def test_cpu_wb97x_direct_uks_hessian_matches_fd_and_pyscf() -> None:
    """CPU Direct wB97X UKS (open-shell) analytic Hessian matches FD (<1e-6) and PySCF."""
    pytest.importorskip("pyscf")
    from generativeqc import Calculator, GridSpec, KsOptions

    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.05, 0.08, 3.05)))
    calc = Calculator(
        method="wb97x-uks",
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(0)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    H = np.asarray(
        calc.hessian(
            atoms, charge=1, multiplicity=2, grid_budget_bytes=512 << 20
        ).matrix,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(H - H.T))) < 1e-10
    H_fd = _central_fd_from_forces(calc, atoms, charge=1, multiplicity=2, step=1e-4)
    np.testing.assert_allclose(H, H_fd, atol=1e-6, rtol=0.0)
    H_pyscf_fd = _pyscf_wb97x_fd_hessian(
        atoms, basis="sto-3g", level=0, charge=1, spin=1, cart=True, step=1e-4
    )
    np.testing.assert_allclose(H, H_pyscf_fd, atol=5e-6, rtol=0.0)


def test_cpu_wb97x_df_rks_hessian_matches_fd_energies() -> None:
    """CPU DF wB97X RKS analytic Hessian & HVP match central 2nd FD of DF energies."""
    from generativeqc import Calculator, GridSpec, KsOptions

    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05)))
    calc = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(0)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    H = np.asarray(
        calc.hessian(
            atoms, charge=0, multiplicity=1, grid_budget_bytes=512 << 20
        ).matrix,
        dtype=np.float64,
    )
    assert H.shape == (6, 6)
    assert float(np.max(np.abs(H - H.T))) < 1e-10

    # Check HVP consistency against full Hessian matrix.
    direction = np.array([[0.12, -0.07, 0.05], [-0.04, 0.09, -0.11]])
    hvp = np.asarray(
        calc.hessian_vector_product(
            atoms,
            direction,
            charge=0,
            multiplicity=1,
            grid_budget_bytes=512 << 20,
        ).value,
        dtype=np.float64,
    ).reshape(-1)
    np.testing.assert_allclose(hvp, H @ direction.reshape(-1), atol=1e-9, rtol=0.0)

    # Check bond-stretch second derivatives against central 2nd FD of DF energies.
    step = 1e-3

    def energy_at(dz0: float, dz1: float) -> float:
        displaced = (("Li", (0.0, 0.0, dz0)), ("H", (0.0, 0.0, 3.05 + dz1)))
        res = calc.singlepoint(
            displaced, charge=0, multiplicity=1, properties=("energy",)
        )
        assert res.converged
        return float(res.energy)

    e0 = energy_at(0.0, 0.0)
    ep = energy_at(0.0, step)
    em = energy_at(0.0, -step)
    d2_z1z1 = (ep - 2.0 * e0 + em) / (step * step)
    assert abs(H[5, 5] - d2_z1z1) < 2e-6

    epp = energy_at(step, step)
    epm = energy_at(step, -step)
    emp = energy_at(-step, step)
    emm = energy_at(-step, -step)
    d2_z0z1 = (epp - epm - emp + emm) / (4.0 * step * step)
    assert abs(H[2, 5] - d2_z0z1) < 2e-6


@pytest.mark.parametrize(
    ("basis_name", "pyscf_basis_name", "aux_name"),
    [
        ("6-31G(d)", "6-31g*", None),
        ("6-31G(d)", "6-31g*", "def2-svp-jkfit"),
        ("def2-SVP", "def2-svp", None),
        ("def2-SVP", "def2-svp", "def2-svp-jkfit"),
    ],
    ids=["6-31Gd-direct", "6-31Gd-df", "def2SVP-direct", "def2SVP-df"],
)
def test_cuda_wb97x_rks_hessian_matches_fd_and_pyscf(
    basis_name: str, pyscf_basis_name: str, aux_name: str | None
) -> None:
    """Opt-in Slurm GPU gate: CUDA Direct & DF wB97X RKS Hessian vs FD (<1e-6) & PySCF."""
    if os.environ.get("GENERATIVEQC_WB97X_HESSIAN_CUDA_TEST") != "1":
        pytest.skip("opt-in Slurm CUDA wB97X Hessian qualification gate")
    pyscf = pytest.importorskip("pyscf")
    from generativeqc import Calculator, GridSpec, KsOptions

    kwargs: dict[str, Any] = {}
    if aux_name is None:
        # HORM-style formaldehyde (CH2O, Bohr): tests C/O/H with d shells and non-trivial modes.
        atoms = (
            ("C", (0.0, 0.0, -1.0)),
            ("O", (0.0, 0.0, 1.28)),
            ("H", (0.0, 1.77, -2.09)),
            ("H", (0.05, -1.75, -2.06)),
        )
        elements = ((1, "H"), (6, "C"), (8, "O"))
    else:
        # Bent H2O (Bohr) with def2-SVP-JKFIT: well-conditioned erf(0.3 r)/r metric
        # gap [3.612e-9, 7.456e-9] (69/113 kept at 5.19e-9), avoiding near-null
        # spectral amplification in second-order metric derivatives.
        atoms = (
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.0, 1.45, 1.12)),
            ("H", (0.03, -1.42, 1.15)),
        )
        elements = ((1, "H"), (8, "O"))
        kwargs["auxiliary_basis"] = _pyscf_basis(
            pyscf, elements, "def2-SVP-JKFIT", aux_name, "spherical"
        )
        kwargs["density_fitting"] = "cuda"
        kwargs["density_fitting_relative_threshold"] = 5.19e-9

    orbital = _pyscf_basis(pyscf, elements, basis_name, pyscf_basis_name, "spherical")
    level = 3
    calc = Calculator(
        method="wb97x-rks",
        basis=orbital,
        basis_representation="spherical",
        device="cuda",
        ks_options=KsOptions(grid=GridSpec.treutler(level)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
        **kwargs,
    )
    assert "hessian" in calc.capabilities.supported_second_order

    natom = len(atoms)
    ndim = 3 * natom
    H = np.asarray(
        calc.hessian(
            atoms,
            charge=0,
            multiplicity=1,
            grid_budget_bytes=1 << 30,
            integral_budget_bytes=512 << 20,
        ).matrix,
        dtype=np.float64,
    )
    assert H.shape == (ndim, ndim)
    assert float(np.max(np.abs(H - H.T))) < 1e-7
    # Translational invariance.
    assert float(np.max(np.abs(H.reshape(natom, 3, natom, 3).sum(axis=0)))) < 1e-6

    if aux_name is None:
        # Verify representative columns spanning all elements (C, O, H) and axes (x, y, z)
        # against both CUDA analytic-force FD (<1e-6) and independent PySCF gradient FD (<2e-5).
        cols = (0, 5, 7)
        H_fd_cols = _central_fd_from_forces(calc, atoms, step=1e-4, columns=cols)
        np.testing.assert_allclose(H[:, cols], H_fd_cols, atol=1e-6, rtol=0.0)
        H_pyscf_cols = _pyscf_wb97x_fd_hessian(
            atoms,
            basis=pyscf_basis_name,
            level=level,
            cart=False,
            auxbasis=None,
            step=1e-4,
            columns=cols,
        )
        np.testing.assert_allclose(H[:, cols], H_pyscf_cols, atol=2e-5, rtol=0.0)
    else:
        # Full 9x9 central FD of CUDA DF analytic forces (<1e-6 Ha/Bohr^2).
        H_fd = _central_fd_from_forces(calc, atoms, step=1e-4)
        np.testing.assert_allclose(H, H_fd, atol=1e-6, rtol=0.0)
        # Independent PySCF DF gradient central FD along atom 0 x (exact grid response).
        # PySCF uses default NWChem grid pruning and untruncated Cholesky DF (~2-3e-5
        # cross-code delta vs unpruned Treutler + 5.19e-9 metric cutoff).
        pyscf_col0 = _pyscf_wb97x_fd_hessian(
            atoms,
            basis=pyscf_basis_name,
            level=level,
            cart=False,
            auxbasis=aux_name,
            step=1e-4,
            columns=(0,),
        )[:, 0]
        np.testing.assert_allclose(H[:, 0], pyscf_col0, atol=5e-5, rtol=0.0)


def test_cuda_wb97x_uks_direct_hessian_matches_fd() -> None:
    """Opt-in Slurm GPU gate: open-shell CUDA Direct wB97X UKS Hessian vs FD & PySCF."""
    if os.environ.get("GENERATIVEQC_WB97X_HESSIAN_CUDA_TEST") != "1":
        pytest.skip("opt-in Slurm CUDA wB97X Hessian qualification gate")
    pyscf = pytest.importorskip("pyscf")
    from generativeqc import Calculator, GridSpec, KsOptions
    from pyscf import dft, gto

    # Bent H2O+ (non-degenerate 2B1 doublet; avoids linear 2Pi SO(2) grid-pinning
    # degeneracy that makes cold-start finite differences asymmetric on OH).
    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 1.45, 1.12)),
        ("H", (0.03, -1.42, 1.15)),
    )
    # 1) 6-31G (s/p): full parity against CUDA UKS analytic-force FD (<1e-6).
    orbital_sp = _pyscf_basis(
        pyscf, ((1, "H"), (8, "O")), "6-31G", "6-31g", "spherical"
    )
    calc_sp = Calculator(
        method="wb97x-uks",
        basis=orbital_sp,
        basis_representation="spherical",
        device="cuda",
        ks_options=KsOptions(grid=GridSpec.treutler(3)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    H_sp = np.asarray(
        calc_sp.hessian(
            atoms,
            charge=1,
            multiplicity=2,
            grid_budget_bytes=1 << 30,
            integral_budget_bytes=512 << 20,
        ).matrix,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(H_sp - H_sp.T))) < 1e-7
    H_sp_fd = _central_fd_from_forces(
        calc_sp, atoms, charge=1, multiplicity=2, step=1e-4
    )
    np.testing.assert_allclose(H_sp, H_sp_fd, atol=1e-6, rtol=0.0)

    # 2) 6-31G(d) (d-shell): verify CUDA UKS Direct Hessian against CPU UKS force FD
    # and independent PySCF UKS total energy parity.
    orbital_d = _pyscf_basis(
        pyscf, ((1, "H"), (8, "O")), "6-31G(d)", "6-31g*", "spherical"
    )
    calc_d = Calculator(
        method="wb97x-uks",
        basis=orbital_d,
        basis_representation="spherical",
        device="cuda",
        ks_options=KsOptions(grid=GridSpec.treutler(3)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    H_d = np.asarray(
        calc_d.hessian(
            atoms,
            charge=1,
            multiplicity=2,
            grid_budget_bytes=1 << 30,
            integral_budget_bytes=512 << 20,
        ).matrix,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(H_d - H_d.T))) < 1e-7
    assert float(np.max(np.abs(H_d.reshape(3, 3, 3, 3).sum(axis=0)))) < 1e-6
    calc_d_cpu = Calculator(
        method="wb97x-uks",
        basis=orbital_d,
        basis_representation="spherical",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(3)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    uks_cols = (0, 4, 8)
    H_d_fd_cols = _central_fd_from_forces(
        calc_d_cpu, atoms, charge=1, multiplicity=2, step=1e-4, columns=uks_cols
    )
    np.testing.assert_allclose(H_d[:, uks_cols], H_d_fd_cols, atol=1e-6, rtol=0.0)
    mol = gto.M(
        atom=list(atoms),
        basis="6-31g*",
        unit="Bohr",
        charge=1,
        spin=1,
        cart=False,
        verbose=0,
    )
    mf = dft.UKS(mol, xc="wb97x")
    mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    assert mf.converged
    cpu_sp = calc_d_cpu.singlepoint(
        atoms, charge=1, multiplicity=2, properties=("energy",)
    )
    assert abs(float(cpu_sp.energy) - float(mf.e_tot)) < 1e-9


def test_cuda_wb97x_wide_grid_hessian() -> None:
    """Opt-in Slurm GPU gate: >96 AO 114-AO benzene wB97X/def2-SVP wide-grid DF HVP on CUDA."""
    if os.environ.get("GENERATIVEQC_WB97X_HESSIAN_CUDA_TEST") != "1":
        pytest.skip("opt-in Slurm CUDA wB97X wide-grid Hessian qualification gate")
    import math

    from generativeqc import Calculator, GridSpec, KsOptions
    from generativeqc_compiler.common.resources import ResourceBudget

    # Benzene (C6H6, Bohr): 12 atoms, 114 spherical def2-SVP AOs (>96 AO wide-grid threshold).
    r_cc, r_ch = 2.63, 4.68
    atoms = tuple(
        [
            (
                "C",
                (
                    r_cc * math.cos(k * math.pi / 3.0),
                    r_cc * math.sin(k * math.pi / 3.0),
                    0.0,
                ),
            )
            for k in range(6)
        ]
        + [
            (
                "H",
                (
                    r_ch * math.cos(k * math.pi / 3.0),
                    r_ch * math.sin(k * math.pi / 3.0),
                    0.0,
                ),
            )
            for k in range(6)
        ]
    )
    # Explicit >=8 GiB device + >=4 GiB grid + >=3 GiB integral budgets opt into
    # the >96 AO wide-grid CUDA Hessian/HVP route.
    calc = Calculator(
        method="wb97x-rks",
        basis="def2-svp",
        auxiliary_basis="sto-3g",
        density_fitting="cuda",
        basis_representation="spherical",
        device="cuda",
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=200,
        resource_budget=ResourceBudget(
            device_bytes=16 << 30, device_reserve_bytes=1 << 30
        ),
    )
    direction = np.zeros((len(atoms), 3), dtype=np.float64)
    direction[0, 0] = 1.0
    hvp = np.asarray(
        calc.hessian_vector_product(
            atoms,
            direction,
            charge=0,
            multiplicity=1,
            grid_budget_bytes=4 << 30,
            integral_budget_bytes=3 << 30,
        ).value,
        dtype=np.float64,
    ).reshape(-1)
    # Verify HVP column 0 against central FD of CUDA analytic forces along atom 0 x.
    step = 1e-4
    grads = []
    for sign in (-1.0, 1.0):
        displaced = tuple(
            (s, (xyz[0] + (sign * step if i == 0 else 0.0), xyz[1], xyz[2]))
            for i, (s, xyz) in enumerate(atoms)
        )
        res = calc.singlepoint(
            displaced, charge=0, multiplicity=1, properties=("energy", "forces")
        )
        assert res.converged and res.forces is not None
        grads.append(-np.asarray(res.forces, dtype=np.float64).reshape(-1))
    fd_col0 = (grads[1] - grads[0]) / (2.0 * step)
    np.testing.assert_allclose(hvp, fd_col0, atol=2e-6, rtol=0.0)


def test_cuda_wb97x_cli_and_python_parity(tmp_path: Path) -> None:
    """Opt-in Slurm GPU gate: C++ CLI and Python CUDA wB97X Hessians agree identically."""
    cli = os.environ.get("GENERATIVEQC_WB97X_CLI")
    if os.environ.get("GENERATIVEQC_WB97X_HESSIAN_CUDA_TEST") != "1" or not cli:
        pytest.skip("opt-in Slurm CUDA wB97X CLI Hessian qualification gate")
    from generativeqc import Calculator, GridSpec, KsOptions

    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.05, 0.08, 3.05)))
    xyz = tmp_path / "lih.xyz"
    xyz.write_text(
        "2\nLiH Bohr\n"
        + "\n".join(f"{s} {x:.15f} {y:.15f} {z:.15f}" for s, (x, y, z) in atoms)
        + "\n"
    )
    proc = subprocess.run(
        [
            cli,
            "hessian",
            str(xyz),
            "--units",
            "bohr",
            "--method",
            "wb97x-rks",
            "--basis",
            "sto-3g",
            "--representation",
            "spherical",
            "--backend",
            "cuda",
            "--grid-level",
            "2",
            "--energy-tolerance",
            "1e-12",
            "--density-tolerance",
            "1e-10",
            "--screening-tolerance",
            "1e-14",
            "--max-iterations",
            "250",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_matrix = np.asarray(json.loads(proc.stdout)["matrix"], dtype=np.float64)
    calc = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        ks_options=KsOptions(grid=GridSpec.treutler(2)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=250,
    )
    py_matrix = np.asarray(
        calc.hessian(
            atoms,
            charge=0,
            multiplicity=1,
            grid_budget_bytes=512 << 20,
        ).matrix,
        dtype=np.float64,
    )
    np.testing.assert_allclose(cli_matrix, py_matrix, atol=1e-8, rtol=0.0)
