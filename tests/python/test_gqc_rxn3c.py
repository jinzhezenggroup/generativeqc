"""End-to-end contract, 1-SRB, domain guard, and CPU/CUDA parity tests for GQC-Rxn-3c (v1.3)."""

from __future__ import annotations

import ctypes
import functools
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    ResourceBudget,
    _native,
    load_gqc_rxn3c_basis,
    method_capabilities,
)
from generativeqc.ecp import load_ecp_basis
from generativeqc.extensions import method as ext_method
from generativeqc_compiler.method import (
    UnsupportedMethod,
    gqc_rxn3c_ma_def2_svp_pol,
    resolve_method,
)
from generativeqc_compiler.method.dispersion import gqc_rxn3c_d4_eeq

ROOT = Path(__file__).resolve().parents[2]
SMALL_GRID = GridSpec(radial_points=24, angular_polar=8, angular_azimuth=16)

H2O_BOHR = (
    ("O", (0.0, 0.0, 0.2216648744)),
    ("H", (0.0, 1.4309006215, -0.8866594976)),
    ("H", (0.0, -1.4309006215, -0.8866594976)),
)
# Non-degenerate bent 2B1 doublet radical (avoids linear 2Pi orbital-orientation
# degeneracy on coarse angular grids while exercising UKS energy and forces).
NH2_BOHR = (
    ("N", (0.0, 0.0, 0.20)),
    ("H", (0.0, 1.50, -0.95)),
    ("H", (0.0, -1.50, -0.95)),
)


@functools.lru_cache(maxsize=1)
def _cuda_available() -> bool:
    """Return True when a CUDA device is visible and the native library supports CUDA."""
    from generativeqc import _cuda_runtime

    # Invoke packaged runtime discovery first so generativeqc[cuda] wheels
    # providing libcudart under site-packages/nvidia are found before probing.
    _cuda_runtime.preload_cuda_runtime_libraries()
    cudart: ctypes.CDLL | None = None
    for lib_name in ("libcudart.so.12", "libcudart.so", "libcudart.so.11.0"):
        cudart = _cuda_runtime._cuda_runtime_handles.get(lib_name)
        if cudart is not None:
            break
    if cudart is None:
        for lib_name in ("libcudart.so.12", "libcudart.so", "libcudart.so.11.0"):
            try:
                cudart = ctypes.CDLL(lib_name)
                break
            except OSError:
                continue
    if cudart is None:
        return False
    count = ctypes.c_int(0)
    err = int(cudart.cudaGetDeviceCount(ctypes.byref(count)))
    if err == 100 or (err == 0 and count.value <= 0):  # cudaErrorNoDevice
        return False
    if err != 0:
        if not Path("/dev/nvidiactl").exists():
            return False
        raise RuntimeError(f"cudaGetDeviceCount failed with CUDA error {err}")
    try:
        calc = Calculator("rhf", basis="sto-3g", device="cuda")
        calc.singlepoint(
            (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))),
            properties=("energy",),
        )
    except NotImplementedError:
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
        basis=gqc_rxn3c_ma_def2_svp_pol(),
        spin=spin,
    )
    assert builtin.identity == composed.identity
    assert builtin.manifest_identity == composed.manifest_identity
    assert builtin.basis == gqc_rxn3c_ma_def2_svp_pol()
    assert ext_method.named("GQC-RXN-3C-ELEC", spin=spin).basis is None


def test_gqc_rxn3c_d4_parameters_match_frozen_v13() -> None:
    """Verify exact frozen v1.3 D4(BJ-EEQ-ATM) parameters."""
    d4 = gqc_rxn3c_d4_eeq()
    assert d4.s6 == 1.0
    assert d4.s8 == float(Fraction(217, 771))
    assert d4.s9 == 1.0
    assert d4.a1 == float(Fraction(9, 20))
    assert d4.a2 == float(Fraction(9, 2))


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
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    assert calculator.method_ir == resolve_method("GQC-RXN-3C", spin=spin)
    assert calculator._basis.identity == load_gqc_rxn3c_basis().identity
    assert calculator._basis.representation == "spherical"
    assert "forces" in calculator.capabilities.supported_properties

    direct_calculator = Calculator(
        method=selector,
        device="cpu",
        density_fitting="none",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    assert "forces" in direct_calculator.capabilities.supported_properties


def test_gqc_rxn3c_bound_basis_native_record_and_rejection() -> None:
    """Native library owns the exact 72-element ma-def2-SVP-pol basis and rejects overrides."""
    library = _native.load_library(device="cpu")
    query = library.generativeqc_bound_basis_record_v1
    query.argtypes = [ctypes.c_char_p]
    query.restype = ctypes.c_char_p

    source = (
        ROOT / "python/generativeqc/data/gqc_rxn3c/ma-def2-svp-pol.json"
    ).read_bytes()
    assert query(b"gqc-rxn-3c") == source
    assert query(b"gqc-rxn-3c-rks") == source
    assert query(b"gqc-rxn-3c-uks") == source
    assert query(b"pbe-rks") is None
    assert query(None) is None

    basis = load_gqc_rxn3c_basis(library=library)
    binding = resolve_method("GQC-RXN-3C").basis
    assert basis.identity == binding.basis_identity
    assert basis.representation == "spherical"
    expected_z = (*range(1, 58), *range(72, 87))
    assert tuple(el.atomic_number for el in basis.elements) == expected_z
    assert sum(1 for el in basis.elements if el.ecp_core_electrons > 0) == 36
    assert load_gqc_rxn3c_basis().identity == basis.identity

    for bad_basis in ("sto-3g", "def2-svp"):
        with pytest.raises(ValueError, match="expected basis"):
            Calculator(
                method="gqc-rxn-3c",
                basis=bad_basis,
                ks_options=KsOptions(grid=SMALL_GRID),
            )


def test_gqc_rxn3c_srb_energy_gradient_hessian_and_domain(
    compiled_probe: Any, native_cxx: Any
) -> None:
    """Verify frozen v1.3 valence-count 1-SRB energy, derivatives, and 72-element guard."""

    def build_probe(directory: Path) -> Path:
        source = directory / "srb_probe.cpp"
        output = directory / "srb_probe.so"
        source.write_text(
            '#include "dft/dispersion/srb_gqc_rxn3c.hpp"\n'
            'extern "C" int eval_srb('
            "std::size_t n, const std::int32_t* z, const double* xyz, "
            "double* e, double* g, double* h) {\n"
            "  return static_cast<int>(generativeqc::dft::dispersion::evaluate_gqc_rxn3c_srb("
            "n, z, xyz, e, g, h));\n"
            "}\n"
            'extern "C" double eval_z_val(std::int32_t z) {\n'
            "  return generativeqc::dft::dispersion::gqc_rxn3c_valence_electron_count(z);\n"
            "}\n",
            encoding="utf-8",
        )
        native_cxx.build_shared(
            (source,),
            output,
            compile_args=("-std=c++20", "-O2", f"-I{ROOT / 'src'}"),
        )
        return output

    lib = ctypes.CDLL(str(compiled_probe("gqc_rxn3c_srb_probe_v13", build_probe)))
    eval_srb = lib.eval_srb
    eval_srb.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    eval_srb.restype = ctypes.c_int
    eval_z_val = lib.eval_z_val
    eval_z_val.argtypes = [ctypes.c_int32]
    eval_z_val.restype = ctypes.c_double

    def call_srb(
        numbers: list[int],
        coords: np.ndarray,
    ) -> tuple[int, float, np.ndarray, np.ndarray]:
        n = len(numbers)
        z_arr = np.asarray(numbers, dtype=np.int32)
        xyz_arr = np.ascontiguousarray(coords, dtype=np.float64)
        energy = ctypes.c_double(0.0)
        grad = np.zeros(3 * n, dtype=np.float64)
        hess = np.zeros((3 * n, 3 * n), dtype=np.float64)
        rc = eval_srb(
            n,
            z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(energy),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hess.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return rc, float(energy.value), grad.reshape(n, 3), hess

    # 1. Verify monotonic periodic-group Z_val across main-group and d-block periods.
    for z in (9, 17, 35, 53, 85):  # F, Cl, Br, I, At
        assert eval_z_val(z) == 7.0
    for z in (6, 14, 32, 50, 82):  # C, Si, Ge, Sn, Pb
        assert eval_z_val(z) == 4.0
    for z in (28, 46, 78):  # Ni, Pd, Pt
        assert eval_z_val(z) == 10.0
    assert eval_z_val(57) == 3.0  # La
    assert eval_z_val(72) == 4.0  # Hf
    assert eval_z_val(86) == 8.0  # Rn

    # 2. All-electron H2O: analytic gradient and Hessian match central finite differences.
    coords = np.array([pos for _, pos in H2O_BOHR], dtype=np.float64)
    rc, e0, g0, h0 = call_srb([8, 1, 1], coords)
    assert rc == 0
    assert e0 < 0.0
    assert np.allclose(h0, h0.T, atol=1e-14)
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

    # 3. Valence-count 1-SRB formula check on HI (Z_val(I)=7, Z_val(H)=1) and LaH (Z_val(La)=3).
    hi_coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.04]], dtype=np.float64)
    rc_hi, e_hi, _, _ = call_srb([53, 1], hi_coords)
    assert rc_hi == 0
    r0_hi = (1.33 + 0.32) * 1.8897261246257702
    expected_e_hi = (
        -(5171.0 / 523000.0) * float(7 * 1) * math.exp(-4.5 * (3.04 / r0_hi) ** 1.5)
    )
    assert math.isclose(e_hi, expected_e_hi, rel_tol=1e-14, abs_tol=1e-15)

    rc_la, e_la, _, _ = call_srb([57, 1], hi_coords)
    assert rc_la == 0
    r0_la = (1.80 + 0.32) * 1.8897261246257702
    expected_e_la = (
        -(5171.0 / 523000.0) * float(3 * 1) * math.exp(-4.5 * (3.04 / r0_la) ** 1.5)
    )
    assert math.isclose(e_la, expected_e_la, rel_tol=1e-14, abs_tol=1e-15)

    rc_hf, _, _, _ = call_srb([72, 1], hi_coords)
    assert rc_hf == 0
    rc_rn, _, _, _ = call_srb([86, 1], hi_coords)
    assert rc_rn == 0

    # 4. 72-element guard: 4f lanthanides Ce-Lu (58..71) and Z <= 0 or Z > 86 fail closed.
    for unsupported_z in (0, 58, 64, 71, 87):
        assert eval_z_val(unsupported_z) < 0.0
        rc_bad, _, _, _ = call_srb([unsupported_z, 1], hi_coords)
        assert rc_bad == 2  # SRBStatus::unsupported_element


def test_gqc_rxn3c_rejects_4f_lanthanides_end_to_end() -> None:
    """Calculator fails closed before SCF for 4f lanthanides Ce-Lu (Z=58..71)."""
    ecp_basis = load_ecp_basis("def2-svp")
    aux_basis = replace(
        ecp_basis,
        name=f"{ecp_basis.name}-aux",
        elements=tuple(
            replace(el, ecp_core_electrons=0, ecp_data=None)
            for el in ecp_basis.elements
        ),
    )
    calc = Calculator(
        method="gqc-rxn-3c-rks",
        auxiliary_basis=aux_basis,
        device="cpu",
        density_fitting="cpu",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    ce_h2 = (
        ("Ce", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, 3.8)),
        ("H", (0.0, 0.0, -3.8)),
    )
    with pytest.raises(
        (ValueError, UnsupportedMethod, RuntimeError),
        match="lanthanide|Ce-Lu|72 Karlsruhe|does not support atomic numbers",
    ):
        calc.singlepoint(ce_h2, charge=2, multiplicity=1, properties=("energy",))


@pytest.mark.parametrize(
    ("method_name", "atoms", "multiplicity"),
    (
        ("gqc-rxn-3c-rks", H2O_BOHR, 1),
        ("gqc-rxn-3c-uks", NH2_BOHR, 2),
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


def test_gqc_rxn3c_prepared_batch_matches_singlepoint() -> None:
    """Prepared batch execution applies D4 and 1-SRB identically to singlepoint."""
    calc = Calculator(
        method="gqc-rxn-3c",
        device="cpu",
        density_fitting="cpu",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    h2o_stretched = (
        ("O", (0.0, 0.0, 0.25)),
        ("H", (0.0, 1.50, -0.90)),
        ("H", (0.0, -1.50, -0.90)),
    )
    sp0 = calc.singlepoint(H2O_BOHR, properties=("energy", "forces"))
    sp1 = calc.singlepoint(h2o_stretched, properties=("energy", "forces"))
    with calc.prepare_batch([H2O_BOHR, h2o_stretched], warm_start=False) as batch:
        results = batch.execute(strict=True, properties=("energy", "forces")).items
    assert len(results) == 2
    for single, batched in ((sp0, results[0]), (sp1, results[1])):
        assert batched.converged
        assert abs(single.energy - batched.energy) < 1.0e-10
        assert (
            np.max(np.abs(np.asarray(single.forces) - np.asarray(batched.forces)))
            < 1.0e-9
        )


@pytest.mark.parametrize(
    ("method_name", "atoms", "multiplicity"),
    (
        ("gqc-rxn-3c-rks", H2O_BOHR, 1),
        ("gqc-rxn-3c-uks", NH2_BOHR, 2),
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


def test_gqc_rxn3c_cuda_auto_precision_matches_fp64() -> None:
    """CUDA DF GQC-Rxn-3c RKS with precision='auto' matches strict FP64 energy & forces."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    common: dict[str, Any] = {
        "method": "gqc-rxn-3c-rks",
        "auxiliary_basis": "def2-svp",
        "device": "cuda",
        "density_fitting": "cuda",
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    fp64_res = Calculator(precision="fp64", **common).singlepoint(
        H2O_BOHR, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    auto_res = Calculator(precision="auto", **common).singlepoint(
        H2O_BOHR, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    assert fp64_res.converged and auto_res.converged
    assert abs(fp64_res.energy - auto_res.energy) < 1.0e-6
    max_force_diff = float(
        np.max(
            np.abs(
                np.asarray(fp64_res.forces, dtype=np.float64)
                - np.asarray(auto_res.forces, dtype=np.float64)
            )
        )
    )
    assert max_force_diff < 5.0e-6, (
        f"CUDA AUTO vs FP64 force diff {max_force_diff:.3e} Eh/bohr"
    )


def test_gqc_rxn3c_heavy_ecp_cpu_and_cuda_parity() -> None:
    """Verify GQC-Rxn-3c supports Karlsruhe def2-ECP heavy elements (HI, I Z=53)."""
    ecp_basis = load_ecp_basis("def2-svp")
    aux_basis = replace(
        ecp_basis,
        name=f"{ecp_basis.name}-aux",
        elements=tuple(
            replace(el, ecp_core_electrons=0, ecp_data=None)
            for el in ecp_basis.elements
        ),
    )
    hi_bohr = (("I", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.04)))
    common: dict[str, Any] = {
        "method": "gqc-rxn-3c-rks",
        "auxiliary_basis": aux_basis,
        "precision": "fp64",
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    cpu_res = Calculator(device="cpu", density_fitting="cpu", **common).singlepoint(
        hi_bohr, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    assert cpu_res.converged
    assert np.all(np.isfinite(cpu_res.forces))

    cpu_auto_res = Calculator(
        device="cpu", density_fitting="auto", **common
    ).singlepoint(hi_bohr, charge=0, multiplicity=1, properties=("energy", "forces"))
    assert cpu_auto_res.converged
    assert abs(cpu_res.energy - cpu_auto_res.energy) < 1.0e-10
    assert (
        float(
            np.max(
                np.abs(
                    np.asarray(cpu_res.forces, dtype=np.float64)
                    - np.asarray(cpu_auto_res.forces, dtype=np.float64)
                )
            )
        )
        < 1.0e-9
    )

    # An explicit ECP-bearing auxiliary basis must be rejected fail-closed on DF paths.
    ecp_aux_calc = Calculator(
        method="gqc-rxn-3c-rks",
        auxiliary_basis=ecp_basis,
        device="cpu",
        density_fitting="cpu",
        precision="fp64",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    with pytest.raises(
        NotImplementedError,
        match="ECP-free auxiliary|ECP density-fitting",
    ):
        ecp_aux_calc.prepare_batch([hi_bohr])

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


def test_gqc_rxn3c_cuda_precision_calculator_fast_matches_standard() -> None:
    """PrecisionCalculator(policy='fast') matches standard FP64 for GQC-Rxn-3c."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    from generativeqc import PrecisionCalculator

    common: dict[str, Any] = {
        "method": "gqc-rxn-3c",
        "auxiliary_basis": "def2-svp",
        "device": "cuda",
        "density_fitting": "cuda",
        "ks_options": KsOptions(grid=GridSpec.treutler(level=2)),
    }
    std_res = PrecisionCalculator(policy="standard", **common).singlepoint(
        H2O_BOHR, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    fast_res = PrecisionCalculator(policy="fast", **common).singlepoint(
        H2O_BOHR, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    assert std_res.converged and fast_res.converged
    assert abs(std_res.energy - fast_res.energy) < 1.0e-5
    max_force_diff = float(
        np.max(
            np.abs(
                np.asarray(std_res.forces, dtype=np.float64)
                - np.asarray(fast_res.forces, dtype=np.float64)
            )
        )
    )
    assert max_force_diff < 1.0e-4, (
        f"PrecisionCalculator fast vs standard force diff {max_force_diff:.3e} Eh/bohr"
    )


def _central_fd_hessian(
    calc: Calculator,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    step_bohr: float = 1.0e-4,
) -> np.ndarray:
    """Compute central finite-difference Hessian from analytic nuclear forces."""
    n_atoms = len(atoms)
    hess = np.zeros((3 * n_atoms, 3 * n_atoms), dtype=np.float64)
    for atom_idx in range(n_atoms):
        for axis in range(3):
            plus = [list(coord) for _, coord in atoms]
            minus = [list(coord) for _, coord in atoms]
            plus[atom_idx][axis] += step_bohr
            minus[atom_idx][axis] -= step_bohr
            f_plus = np.asarray(
                calc.singlepoint(
                    tuple(
                        (sym, (c[0], c[1], c[2]))
                        for (sym, _), c in zip(atoms, plus, strict=True)
                    ),
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy", "forces"),
                ).forces,
                dtype=np.float64,
            )
            f_minus = np.asarray(
                calc.singlepoint(
                    tuple(
                        (sym, (c[0], c[1], c[2]))
                        for (sym, _), c in zip(atoms, minus, strict=True)
                    ),
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy", "forces"),
                ).forces,
                dtype=np.float64,
            )
            hess[:, 3 * atom_idx + axis] = -(f_plus.ravel() - f_minus.ravel()) / (
                2.0 * step_bohr
            )
    return hess


def test_gqc_rxn3c_srb_second_order_hvp_matches_fd() -> None:
    """Verify Python 1-SRB analytic second-order HVP against central finite differences."""
    from generativeqc.d3_hessian import NativeGqcRxn3cSrbSecondOrder

    elements = (53, 8, 1)  # Exercises def2-ECP valence Z_val(I)=7, O=6, H=1
    coords = np.array(
        [[0.0, 0.0, 0.0], [3.6, 0.4, -0.2], [4.2, 1.8, 0.5]], dtype=np.float64
    )
    owner = NativeGqcRxn3cSrbSecondOrder(elements, coords)

    def srb_energy(xyz: np.ndarray) -> float:
        total = 0.0
        for a in range(len(elements)):
            for b in range(a + 1, len(elements)):
                r = float(np.linalg.norm(xyz[a] - xyz[b]))
                r0 = owner._rcov[a] + owner._rcov[b]
                u = r / r0
                total -= (
                    owner._WEIGHT
                    * owner._z_val[a]
                    * owner._z_val[b]
                    * math.exp(-owner._ETA * u * math.sqrt(u))
                )
        return total

    hess = np.column_stack(
        [owner.hvp(np.eye(9)[col].reshape(3, 3)).value.ravel() for col in range(9)]
    )
    np.testing.assert_allclose(hess, hess.T, atol=1.0e-14, rtol=0.0)
    rng = np.random.default_rng(7)
    direction = rng.normal(size=(3, 3))
    np.testing.assert_allclose(
        owner.hvp(direction).value.ravel(),
        hess @ direction.ravel(),
        atol=1.0e-14,
        rtol=0.0,
    )
    step = 1.0e-4
    fd_grad_dir = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for ax in range(3):
            p = coords.copy()
            m = coords.copy()
            p[i, ax] += step
            m[i, ax] -= step
            # Second directional derivative along `direction` via 4-point stencil
            e_pp = srb_energy(p + step * direction)
            e_pm = srb_energy(p - step * direction)
            e_mp = srb_energy(m + step * direction)
            e_mm = srb_energy(m - step * direction)
            fd_grad_dir[i, ax] = (e_pp - e_pm - e_mp + e_mm) / (4.0 * step * step)
    np.testing.assert_allclose(
        owner.hvp(direction).value, fd_grad_dir, atol=1.0e-8, rtol=1.0e-6
    )


def test_gqc_rxn3c_srb_second_order_validation_identity_and_budget_fallback() -> None:
    """1-SRB second-order enforces input/budget checks, direction identity, and fallback parity."""
    from generativeqc.d3_hessian import NativeGqcRxn3cSrbSecondOrder

    coords = np.array(
        [[0.0, 0.0, 0.0], [3.6, 0.4, -0.2], [4.2, 1.8, 0.5], [-2.5, 1.1, 0.9]],
        dtype=np.float64,
    )
    elements = (53, 8, 1, 6)

    # Distinct Cartesian directions must produce distinct HVP identities.
    owner_cached = NativeGqcRxn3cSrbSecondOrder(elements, coords)
    assert owner_cached._pair_cache is not None
    d1 = np.zeros_like(coords)
    d1[0, 0] = 1.0
    d2 = np.zeros_like(coords)
    d2[0, 1] = 1.0
    res1 = owner_cached.hvp(d1)
    res2 = owner_cached.hvp(d2)
    assert res1.identity != res2.identity
    assert res1.identity == owner_cached.hvp(d1).identity

    # Tight budget admits base workspace but disables pair cache, matching cached values.
    base_bytes = 4 * coords.nbytes
    owner_fallback = NativeGqcRxn3cSrbSecondOrder(
        elements, coords, max_workspace_bytes=base_bytes + 64
    )
    assert owner_fallback._pair_cache is None
    rng = np.random.default_rng(19)
    direction = rng.normal(size=coords.shape)
    np.testing.assert_allclose(
        owner_fallback.hvp(direction).value,
        owner_cached.hvp(direction).value,
        atol=1.0e-15,
        rtol=0.0,
    )
    assert (
        owner_fallback.hvp(direction).identity == owner_cached.hvp(direction).identity
    )

    # Insufficient budget for base workspace must raise MemoryError.
    with pytest.raises(MemoryError, match="workspace exceeds budget"):
        NativeGqcRxn3cSrbSecondOrder(elements, coords, max_workspace_bytes=base_bytes)

    # Non-integer / boolean elements and complex coordinates/directions must be rejected.
    with pytest.raises(ValueError, match="integer sequence"):
        NativeGqcRxn3cSrbSecondOrder((6.5, 8.0, 1.0, 6.0), coords)
    with pytest.raises(ValueError, match="integer sequence"):
        NativeGqcRxn3cSrbSecondOrder((True, False, True, True), coords)
    with pytest.raises(ValueError, match="finite real"):
        NativeGqcRxn3cSrbSecondOrder(elements, coords + 1j * np.ones_like(coords))
    with pytest.raises(ValueError, match="finite real"):
        owner_cached.hvp(direction + 1j * np.ones_like(direction))

    # Coincident atoms must raise ValueError on both cached and fallback paths.
    coincident = coords.copy()
    coincident[1] = coincident[0]
    with pytest.raises(ValueError, match="coincident atoms"):
        NativeGqcRxn3cSrbSecondOrder(elements, coincident)
    coincident_fb = NativeGqcRxn3cSrbSecondOrder(
        elements, coincident, max_workspace_bytes=base_bytes + 64
    )
    with pytest.raises(ValueError, match="coincident atoms"):
        coincident_fb.hvp(direction)


def test_gqc_rxn3c_fast_xc_expression_identity_matches_method_ir() -> None:
    """Fast spin-decomposed GQC-Rxn-3c XC emitter preserves the canonical identity."""
    from generativeqc_compiler.method.spec import SemilocalXCPrimitive
    from generativeqc_compiler.xc.gqc_rxn3c_stationary import (
        _canonical_gqc_rxn3c_expression_identity,
    )
    from generativeqc_compiler.xc.semilocal_codegen import build_roots

    method_ir = resolve_method("GQC-RXN-3C", spin="polarized")
    semilocal = next(
        p.functional
        for p in method_ir.primitives
        if isinstance(p, SemilocalXCPrimitive)
    )
    _, _, expected = build_roots(
        semilocal, ((), *((i,) for i in range(7))), production=True
    )
    assert _canonical_gqc_rxn3c_expression_identity() == expected


def test_gqc_rxn3c_cpu_hessian_elec_rks_and_uks_matches_fd(tmp_path: Path) -> None:
    """Verify CPU direct analytic Hessian for GQC-Rxn-3c-ELEC RKS and UKS against FD."""
    h2 = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4)))
    h2_plus = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.0)))
    grid = GridSpec(radial_points=12, angular_polar=6, angular_azimuth=12)
    for selector, atoms, chg, mult in (
        ("gqc-rxn-3c-elec-rks", h2, 0, 1),
        ("gqc-rxn-3c-elec-uks", h2_plus, 1, 2),
    ):
        calc = Calculator(
            method=selector,
            basis="sto-3g",
            device="cpu",
            precision="fp64",
            density_fitting="none",
            ks_options=KsOptions(grid=grid),
            energy_tolerance=1.0e-12,
            density_tolerance=1.0e-9,
        )
        res = calc.hessian(atoms, charge=chg, multiplicity=mult, cache=tmp_path)
        np.testing.assert_allclose(res.matrix, res.matrix.T, atol=1.0e-8, rtol=0.0)
        h_fd = _central_fd_hessian(calc, atoms, charge=chg, multiplicity=mult)
        np.testing.assert_allclose(res.matrix, h_fd, atol=5.0e-6, rtol=1.0e-4)


def test_gqc_rxn3c_cuda_hessian_and_hvp_df_rks_matches_fd() -> None:
    """Verify CUDA DF RKS GQC-Rxn-3c analytic Hessian/HVP (FP64, AUTO, ELEC) vs FD."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    calc_fp64 = Calculator(
        method="gqc-rxn-3c",
        device="cuda",
        precision="fp64",
        density_fitting="cuda",
        auxiliary_basis="def2-svp-rifit",
        density_fitting_relative_threshold=1.0e-8,
        energy_tolerance=1.0e-13,
        density_tolerance=1.0e-11,
    )
    hess = calc_fp64.hessian(H2O_BOHR)
    np.testing.assert_allclose(hess.matrix, hess.matrix.T, atol=1.0e-7, rtol=0.0)
    h_fd = _central_fd_hessian(calc_fp64, H2O_BOHR)
    np.testing.assert_allclose(hess.matrix, h_fd, atol=5.0e-5, rtol=1.0e-4)
    assert hess.diagnostics["df_workspace_bytes"] > 0
    assert not hess.diagnostics["numerical_host_fallbacks"]

    direction = np.array(
        [[0.15, -0.25, 0.3], [-0.4, 0.2, 0.1], [0.25, 0.05, -0.4]],
        dtype=np.float64,
    )
    hvp = calc_fp64.hessian_vector_product(H2O_BOHR, direction)
    np.testing.assert_allclose(
        hvp.value.ravel(), hess.matrix @ direction.ravel(), atol=1.0e-7, rtol=1.0e-6
    )

    # Also verify default def2-universal-jkfit auxiliary basis at default threshold.
    calc_jkfit = Calculator(
        method="gqc-rxn-3c",
        device="cuda",
        precision="fp64",
        density_fitting="cuda",
        auxiliary_basis="def2-universal-jkfit",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    hess_jkfit = calc_jkfit.hessian(H2O_BOHR)
    np.testing.assert_allclose(
        hess_jkfit.matrix, hess_jkfit.matrix.T, atol=1.0e-6, rtol=0.0
    )

    calc_auto = Calculator(
        method="gqc-rxn-3c",
        device="cuda",
        precision="auto",
        density_fitting="cuda",
        auxiliary_basis="def2-svp-rifit",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-9,
    )
    hess_auto = calc_auto.hessian(H2O_BOHR)
    np.testing.assert_allclose(hess_auto.matrix, hess.matrix, atol=5.0e-5, rtol=1.0e-4)

    calc_elec = Calculator(
        method="gqc-rxn-3c-elec-rks",
        basis="def2-svp",
        device="cuda",
        precision="fp64",
        density_fitting="cuda",
        auxiliary_basis="def2-svp-rifit",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-9,
    )
    hess_elec = calc_elec.hessian(H2O_BOHR)
    np.testing.assert_allclose(
        hess_elec.matrix, hess_elec.matrix.T, atol=1.0e-6, rtol=0.0
    )


def test_gqc_rxn3c_cuda_hessian_direct_rks_and_ecp() -> None:
    """Verify CUDA Direct RKS GQC-Rxn-3c Hessian (H2O and heavy scalar def2-ECP HI)."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    calc = Calculator(
        method="gqc-rxn-3c-rks",
        device="cuda",
        precision="fp64",
        density_fitting="none",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-9,
    )
    hess = calc.hessian(H2O_BOHR)
    np.testing.assert_allclose(hess.matrix, hess.matrix.T, atol=1.0e-7, rtol=0.0)
    h_fd = _central_fd_hessian(calc, H2O_BOHR)
    np.testing.assert_allclose(hess.matrix, h_fd, atol=5.0e-5, rtol=1.0e-4)

    hi_bohr = (("I", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.04)))
    hess_hi = calc.hessian(hi_bohr)
    np.testing.assert_allclose(hess_hi.matrix, hess_hi.matrix.T, atol=1.0e-8, rtol=0.0)
    # Verify H-z column against central-FD forces (diatomic bond-stretch mode).
    step = 1.0e-4
    f_plus = np.asarray(
        calc.singlepoint(
            (("I", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.04 + step))),
            properties=("energy", "forces"),
        ).forces,
        dtype=np.float64,
    )
    f_minus = np.asarray(
        calc.singlepoint(
            (("I", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.04 - step))),
            properties=("energy", "forces"),
        ).forces,
        dtype=np.float64,
    )
    col_fd = -(f_plus.ravel() - f_minus.ravel()) / (2.0 * step)
    np.testing.assert_allclose(hess_hi.matrix[:, 5], col_fd, atol=5.0e-5, rtol=1.0e-4)


def test_gqc_rxn3c_cuda_hessian_uks_df_matches_fd() -> None:
    """Verify CUDA DF UKS GQC-Rxn-3c analytic Hessian for open-shell NH2 against FD."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    calc = Calculator(
        method="gqc-rxn-3c-uks",
        device="cuda",
        precision="fp64",
        density_fitting="cuda",
        auxiliary_basis="def2-svp-rifit",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-9,
    )
    hess = calc.hessian(NH2_BOHR, multiplicity=2)
    np.testing.assert_allclose(hess.matrix, hess.matrix.T, atol=1.0e-6, rtol=0.0)
    h_fd = _central_fd_hessian(calc, NH2_BOHR, multiplicity=2)
    np.testing.assert_allclose(hess.matrix, h_fd, atol=5.0e-5, rtol=1.0e-4)


def test_gqc_rxn3c_cuda_hessian_wide_grid_ethanol() -> None:
    """Verify wide-grid (nao > 96) CUDA DF GQC-Rxn-3c Hessian and HVP on ethanol."""
    if not _cuda_available():
        pytest.skip("CUDA native library is not available")

    bohr = 1.0 / 0.529177210903
    ethanol = tuple(
        (sym, (x * bohr, y * bohr, z * bohr))
        for sym, (x, y, z) in (
            ("C", (-0.0011, 1.0831, 0.0080)),
            ("C", (0.0020, -0.4220, 0.0020)),
            ("O", (1.3510, -0.8710, -0.0010)),
            ("H", (-1.0310, 1.4540, 0.0090)),
            ("H", (0.5110, 1.4710, 0.8920)),
            ("H", (0.5110, 1.4640, -0.8790)),
            ("H", (-0.5160, -0.8080, -0.8830)),
            ("H", (-0.5160, -0.8010, 0.8890)),
            ("H", (1.3840, -1.8320, -0.0050)),
        )
    )
    calc = Calculator(
        method="gqc-rxn-3c",
        device="cuda",
        precision="fp64",
        density_fitting="cuda",
        auxiliary_basis="def2-svp-rifit",
        density_fitting_relative_threshold=1.0e-8,
        energy_tolerance=1.0e-13,
        density_tolerance=1.0e-11,
        resource_budget=ResourceBudget(
            device_bytes=16 << 30, device_reserve_bytes=1 << 30
        ),
    )
    hess = calc.hessian(
        ethanol,
        grid_budget_bytes=4 << 30,
        integral_budget_bytes=3 << 30,
    )
    np.testing.assert_allclose(hess.matrix, hess.matrix.T, atol=2.0e-6, rtol=0.0)
    assert hess.diagnostics["df_workspace_bytes"] > 0
    assert not hess.diagnostics["numerical_host_fallbacks"]

    rng = np.random.default_rng(13)
    direction = rng.normal(size=(len(ethanol), 3))
    hvp = calc.hessian_vector_product(
        ethanol,
        direction,
        grid_budget_bytes=4 << 30,
        integral_budget_bytes=3 << 30,
    )
    np.testing.assert_allclose(
        hvp.value.ravel(), hess.matrix @ direction.ravel(), atol=2.0e-7, rtol=1.0e-6
    )
