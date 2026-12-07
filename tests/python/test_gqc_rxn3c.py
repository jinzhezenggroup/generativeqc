"""End-to-end contract, 1-SRB, and CPU/CUDA parity tests for GQC-Rxn-3c."""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    import_bse,
    method_capabilities,
)
from generativeqc.extensions import method as ext_method
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.dispersion import gqc_rxn3c_d4_eeq

ROOT = Path(__file__).resolve().parents[2]
SMALL_GRID = GridSpec(radial_points=24, angular_polar=8, angular_azimuth=16)

H2O_BOHR = (
    ("O", (0.0, 0.0, 0.2216648744)),
    ("H", (0.0, 1.4309006215, -0.8866594976)),
    ("H", (0.0, -1.4309006215, -0.8866594976)),
)
OH_BOHR = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.8330343409)),
)


def _cuda_available() -> bool:
    try:
        from generativeqc import _native

        _native.load_library(device="cuda")
    except (OSError, RuntimeError, NotImplementedError):
        return False
    return True


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_gqc_rxn3c_method_ir_identity_matches_composed(spin: str) -> None:
    """Built-in GQC-RXN-3C MethodIR identity must match exact-rational composition."""
    builtin = ext_method.named("GQC-RXN-3C", spin=spin)
    composed = ext_method.compose(
        "GQC-RXN-3C",
        semilocal_components=(
            ("MGGA_X_GQC_RXN_3C", "1"),
            ("MGGA_C_GQC_RXN_3C", "1"),
        ),
        short_range_exchange="1/10",
        long_range_exchange="1",
        range_omega="3/10",
        dispersion=gqc_rxn3c_d4_eeq(),
        spin=spin,
    )
    assert builtin.identity == composed.identity
    assert builtin.manifest_identity == composed.manifest_identity


@pytest.mark.parametrize(
    ("selector", "spin"),
    (
        ("gqc-rxn-3c", "unpolarized"),
        ("gqc-rxn-3c-rks", "unpolarized"),
        ("gqc-rxn-3c-uks", "polarized"),
    ),
)
def test_gqc_rxn3c_public_selectors_and_capabilities(selector: str, spin: str) -> None:
    """Public composite selectors resolve to the canonical GQC-RXN-3C graph."""
    capabilities = method_capabilities(selector)
    assert capabilities.method == selector
    assert capabilities.family == "density_functional"
    assert capabilities.available
    assert capabilities.supports_batch
    assert capabilities.supported_properties == frozenset({"energy"})

    calculator = Calculator(
        method=selector,
        basis="def2-svp",
        basis_representation="spherical",
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    assert calculator.method_ir == resolve_method("GQC-RXN-3C", spin=spin)
    assert "forces" in calculator.capabilities.supported_properties


def test_gqc_rxn3c_srb_energy_gradient_hessian_and_domain(
    compiled_probe: Any, native_cxx: Any
) -> None:
    """Verify exact 1-SRB energy, analytic gradient/Hessian vs FD, Z_eff, and domain bounds."""

    def build_probe(directory: Path) -> Path:
        source = directory / "srb_probe.cpp"
        output = directory / "srb_probe.so"
        source.write_text(
            '#include "dft/dispersion/srb_gqc_rxn3c.hpp"\n'
            'extern "C" int eval_srb('
            "std::size_t n, const std::int32_t* z, const double* xyz, "
            "const std::int32_t* ecp, double* e, double* g, double* h) {\n"
            "  return static_cast<int>(generativeqc::dft::dispersion::evaluate_gqc_rxn3c_srb("
            "n, z, xyz, e, g, h, ecp));\n"
            "}\n",
            encoding="utf-8",
        )
        native_cxx.build_shared(
            (source,),
            output,
            compile_args=("-std=c++20", "-O2", f"-I{ROOT / 'src'}"),
        )
        return output

    lib = ctypes.CDLL(str(compiled_probe("gqc_rxn3c_srb_probe", build_probe)))
    eval_srb = lib.eval_srb
    eval_srb.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    eval_srb.restype = ctypes.c_int

    def call_srb(
        numbers: list[int],
        coords: np.ndarray,
        ecp_cores: list[int] | None = None,
    ) -> tuple[int, float, np.ndarray, np.ndarray]:
        n = len(numbers)
        z_arr = np.asarray(numbers, dtype=np.int32)
        xyz_arr = np.ascontiguousarray(coords, dtype=np.float64)
        ecp_arr = (
            np.asarray(ecp_cores, dtype=np.int32) if ecp_cores is not None else None
        )
        energy = ctypes.c_double(0.0)
        grad = np.zeros(3 * n, dtype=np.float64)
        hess = np.zeros((3 * n, 3 * n), dtype=np.float64)
        rc = eval_srb(
            n,
            z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            (
                ecp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if ecp_arr is not None
                else None
            ),
            ctypes.byref(energy),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hess.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return rc, float(energy.value), grad.reshape(n, 3), hess

    # 1. All-electron H2O: analytic gradient and Hessian match central finite differences.
    coords = np.array([pos for _, pos in H2O_BOHR], dtype=np.float64)
    rc, e0, g0, h0 = call_srb([8, 1, 1], coords)
    assert rc == 0
    assert e0 < 0.0
    assert np.allclose(h0, h0.T, atol=1e-14)
    # Translational invariance: sum of atomic gradients is zero.
    assert np.allclose(g0.sum(axis=0), 0.0, atol=1e-14)

    step = 1.0e-5
    g_fd = np.zeros_like(g0)
    h_fd = np.zeros_like(h0)
    for idx in range(coords.size):
        plus = coords.copy().ravel()
        minus = coords.copy().ravel()
        plus[idx] += step
        minus[idx] -= step
        rc_p, e_p, g_p, _ = call_srb([8, 1, 1], plus.reshape(-1, 3))
        rc_m, e_m, g_m, _ = call_srb([8, 1, 1], minus.reshape(-1, 3))
        assert rc_p == 0 and rc_m == 0
        g_fd.ravel()[idx] = (e_p - e_m) / (2.0 * step)
        h_fd[:, idx] = (g_p.ravel() - g_m.ravel()) / (2.0 * step)
    assert np.max(np.abs(g0 - g_fd)) < 1.0e-10
    assert np.max(np.abs(h0 - h_fd)) < 1.0e-9

    # 2. Effective valence nuclear charge Z_eff = Z - n_ecp for heavy element I (Z=53, n_ecp=28).
    hi_coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.04]], dtype=np.float64)
    rc_hi, e_hi, _, _ = call_srb([53, 1], hi_coords)
    assert rc_hi == 0
    r0_hi = (1.33 + 0.32) * 1.8897261246257702
    expected_e_hi = (
        -(306.0 / 75727.0)
        * float((53 - 28) * 1)
        * math.exp(-4.5 * (3.04 / r0_hi) ** 1.5)
    )
    assert math.isclose(e_hi, expected_e_hi, rel_tol=1e-14, abs_tol=1e-15)

    # Explicit ecp_core overrides default count when provided.
    rc_la, e_la, _, _ = call_srb([57, 1], hi_coords, ecp_cores=[46, 0])
    assert rc_la == 0
    r0_la = (1.80 + 0.32) * 1.8897261246257702
    expected_e_la = (
        -(306.0 / 75727.0)
        * float((57 - 46) * 1)
        * math.exp(-4.5 * (3.04 / r0_la) ** 1.5)
    )
    assert math.isclose(e_la, expected_e_la, rel_tol=1e-14, abs_tol=1e-15)

    # 3. Unsupported element outside H-Rn (Z > 86 or Z <= 0) fails closed.
    rc_fr, _, _, _ = call_srb([87, 1], hi_coords)
    assert rc_fr == 2  # SRBStatus::unsupported_element
    rc_zero, _, _, _ = call_srb([0, 1], hi_coords)
    assert rc_zero == 2


@pytest.mark.parametrize(
    ("method_name", "atoms", "multiplicity"),
    (
        ("gqc-rxn-3c-rks", H2O_BOHR, 1),
        ("gqc-rxn-3c-uks", OH_BOHR, 2),
    ),
)
def test_gqc_rxn3c_cpu_analytic_forces_match_finite_difference(
    method_name: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
) -> None:
    """Native CPU GQC-Rxn-3c RKS/UKS analytic forces match central finite differences."""
    calc = Calculator(
        method=method_name,
        basis="def2-svp",
        basis_representation="spherical",
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    res = calc.singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy", "forces")
    )
    assert res.converged
    analytic = np.asarray(res.forces, dtype=np.float64)
    assert analytic.shape == (len(atoms), 3)
    assert np.all(np.isfinite(analytic))

    step = 1.0e-4
    fd_forces = np.zeros_like(analytic)
    base_coords = np.array([pos for _, pos in atoms], dtype=np.float64)
    symbols = [sym for sym, _ in atoms]
    for atom_idx in range(len(atoms)):
        for axis in range(3):
            plus = base_coords.copy()
            minus = base_coords.copy()
            plus[atom_idx, axis] += step
            minus[atom_idx, axis] -= step
            e_plus = calc.singlepoint(
                [(s, tuple(p)) for s, p in zip(symbols, plus, strict=True)],
                charge=0,
                multiplicity=multiplicity,
                properties=("energy",),
            ).energy
            e_minus = calc.singlepoint(
                [(s, tuple(p)) for s, p in zip(symbols, minus, strict=True)],
                charge=0,
                multiplicity=multiplicity,
                properties=("energy",),
            ).energy
            fd_forces[atom_idx, axis] = -(e_plus - e_minus) / (2.0 * step)

    max_err = float(np.max(np.abs(analytic - fd_forces)))
    assert max_err < 5.0e-6, f"max analytic-vs-FD force error {max_err:.3e} Eh/bohr"


@pytest.mark.parametrize(
    ("method_name", "atoms", "multiplicity"),
    (
        ("gqc-rxn-3c-rks", H2O_BOHR, 1),
        ("gqc-rxn-3c-uks", OH_BOHR, 2),
    ),
)
def test_gqc_rxn3c_cpu_cuda_energy_and_force_parity(
    method_name: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
) -> None:
    """Native CUDA GQC-Rxn-3c RKS/UKS energy and forces match native CPU."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    common: dict[str, Any] = {
        "method": method_name,
        "basis": "def2-svp",
        "basis_representation": "spherical",
        "auxiliary_basis": "def2-svp",
        "precision": "fp64",
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    cpu_res = Calculator(device="cpu", density_fitting="cpu", **common).singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy", "forces")
    )
    cuda_res = Calculator(device="cuda", density_fitting="cuda", **common).singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy", "forces")
    )
    assert cpu_res.converged and cuda_res.converged
    assert abs(cpu_res.energy - cuda_res.energy) < 1.0e-6
    max_force_diff = float(
        np.max(
            np.abs(
                np.asarray(cpu_res.forces, dtype=np.float64)
                - np.asarray(cuda_res.forces, dtype=np.float64)
            )
        )
    )
    assert max_force_diff < 5.0e-6, f"CPU/CUDA force diff {max_force_diff:.3e} Eh/bohr"


def test_gqc_rxn3c_heavy_ecp_cpu_and_cuda_parity() -> None:
    """Verify GQC-Rxn-3c supports Karlsruhe def2-ECP heavy elements (HI, I Z=53)."""
    ecp_dir = ROOT / "tests/data/global_hybrid_ecp"
    manifest = json.loads((ecp_dir / "manifest.json").read_text(encoding="utf-8"))
    basis = import_bse(
        ecp_dir / manifest["file"],
        source=manifest["source_repository"],
        source_version=manifest["source_commit"],
        license=manifest["license"],
        representation="spherical",
    )
    aux_basis = replace(
        basis,
        name=f"{basis.name}-aux",
        elements=tuple(
            replace(el, ecp_core_electrons=0, ecp_data=None) for el in basis.elements
        ),
    )
    hi_bohr = (("I", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.04)))
    common: dict[str, Any] = {
        "method": "gqc-rxn-3c-rks",
        "basis": basis,
        "basis_representation": "spherical",
        "auxiliary_basis": aux_basis,
        "precision": "fp64",
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    cpu_res = Calculator(device="cpu", density_fitting="cpu", **common).singlepoint(
        hi_bohr, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    assert cpu_res.converged
    assert np.all(np.isfinite(cpu_res.forces))

    if _cuda_available():
        cuda_res = Calculator(
            device="cuda", density_fitting="cuda", **common
        ).singlepoint(
            hi_bohr, charge=0, multiplicity=1, properties=("energy", "forces")
        )
        assert cuda_res.converged
        assert abs(cpu_res.energy - cuda_res.energy) < 1.0e-6
        max_force_diff = float(
            np.max(
                np.abs(
                    np.asarray(cpu_res.forces, dtype=np.float64)
                    - np.asarray(cuda_res.forces, dtype=np.float64)
                )
            )
        )
        assert max_force_diff < 5.0e-6, (
            f"HI ECP CPU/CUDA force diff {max_force_diff:.3e} Eh/bohr"
        )
