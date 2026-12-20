"""Unit and PySCF-validated integration tests for optional Davidson SCF stability checks."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc.orbital_stability import (
    StabilityChannelResult,
    StabilityCheckOptions,
    StabilityReport,
    normalize_stability_check,
    solve_orbital_stability_davidson,
)

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def _has_native_stability_library() -> bool:
    return _native.bind_orbital_stability_library() is not None


_requires_native_stability = pytest.mark.skipif(
    not _has_native_stability_library(),
    reason="libgenerativeqc with generativeqc_orbital_stability_davidson_v1 is not available",
)


def _pyscf_seeger_pople_lowest_eigenvalue(
    atoms_bohr: list[tuple[str, tuple[float, float, float]]],
    *,
    basis: str,
    xc: str | None,
    singlet: bool,
) -> tuple[float, bool]:
    """Compute PySCF's exact Seeger-Pople A+B lowest eigenvalue and stability verdict."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft, gto, scf
    from pyscf.scf import stability
    from pyscf.soscf import newton_ah

    del pyscf
    mol = gto.M(atom=atoms_bohr, unit="Bohr", basis=basis, cart=True, verbose=0)
    if xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.kernel()
    assert mf.converged

    _, _, stable_i, stable_e = mf.stability(
        internal=True, external=True, return_status=True
    )
    nocc = mol.nelectron // 2
    nmo = mf.mo_coeff.shape[1]
    nvir = nmo - nocc
    dim = nocc * nvir
    if singlet:
        _, hop_i, _ = newton_ah.gen_g_hop_rhf(
            mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False
        )
        # PySCF's newton_ah.gen_g_hop_rhf * 2 equals 4 * Seeger-Pople (A+B)_internal.
        action = lambda x: (hop_i(x).real * 2.0) / 4.0
    else:
        _, _, hop_e, _ = stability._gen_hop_rhf_external(mf, with_symmetry=False)
        # PySCF's _gen_hop_rhf_external hop2 equals 1 * Seeger-Pople (A+B)_external.
        action = lambda x: hop_e(x).real

    hess = np.zeros((dim, dim), dtype=np.float64)
    for idx in range(dim):
        x = np.zeros(dim, dtype=np.float64)
        x[idx] = 1.0
        hess[:, idx] = action(x)
    evals = np.linalg.eigvalsh(0.5 * (hess + hess.T))
    return float(evals[0]), bool(stable_i if singlet else stable_e)


# ---------------------------------------------------------------------------
# Pure Python option validation & serialization tests
# ---------------------------------------------------------------------------


def test_normalize_stability_check_modes() -> None:
    """All shorthand switch values map cleanly and default disables Davidson checks."""
    assert normalize_stability_check(None) is None
    assert normalize_stability_check(False) is None
    assert normalize_stability_check("none") is None
    assert normalize_stability_check("off") is None

    internal_only = normalize_stability_check(True)
    assert internal_only == StabilityCheckOptions(internal=True, external=False)
    assert normalize_stability_check("internal") == internal_only

    external_only = normalize_stability_check("external")
    assert external_only == StabilityCheckOptions(internal=False, external=True)

    both = normalize_stability_check("both")
    assert both == StabilityCheckOptions(internal=True, external=True)
    assert normalize_stability_check("full") == both

    custom = StabilityCheckOptions(
        internal=True, external=True, max_subspace_directions=64
    )
    assert normalize_stability_check(custom) is custom

    with pytest.raises(ValueError, match="unknown stability_check"):
        normalize_stability_check("invalid-mode")
    with pytest.raises(TypeError, match="stability_check"):
        normalize_stability_check(123)  # type: ignore[arg-type]


def test_stability_check_options_validation() -> None:
    """Invalid channel combinations, non-bool flags, and bad tolerances are rejected."""
    with pytest.raises(ValueError, match="at least one"):
        StabilityCheckOptions(internal=False, external=False)
    with pytest.raises(TypeError, match="bool"):
        StabilityCheckOptions(internal=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="instability_threshold"):
        StabilityCheckOptions(instability_threshold=0.0)
    with pytest.raises(ValueError, match="davidson_residual_tolerance"):
        StabilityCheckOptions(davidson_residual_tolerance=-1e-6)
    with pytest.raises(ValueError, match="screening_tolerance"):
        StabilityCheckOptions(screening_tolerance=-1.0)
    with pytest.raises(ValueError, match="tile_points"):
        StabilityCheckOptions(tile_points=2**31)
    normalized = StabilityCheckOptions(tile_points=np.int64(256))  # type: ignore[arg-type]
    assert type(normalized.tile_points) is int
    assert normalized.tile_points == 256
    with pytest.raises(ValueError, match="finite 1D FP64"):
        solve_orbital_stability_davidson(
            np.array([1.0j]),
            lambda v: v,
            channel="internal",
            transition="RHF->RHF",
        )


def test_d4_and_gcp_second_order_reject_noncanonical_specs_and_wrapped_elements() -> (
    None
):
    """D4/gCP second-order admission rejects non-canonical cutoffs/specs and int32-wrapped Z."""
    from dataclasses import replace

    from generativeqc.d3_hessian import (
        NativeD4SecondOrder,
        NativeGcpSecondOrder,
        additive_second_order_specs,
    )
    from generativeqc_compiler.method import resolve_method
    from generativeqc_compiler.method.dispersion import (
        D4Spec,
        DispersionCorrectionPrimitive,
    )
    from generativeqc_compiler.method.gcp import (
        GeometricCounterpoisePrimitive,
        r2scan3c_gcp,
    )

    graph = resolve_method("R2SCAN-3c", spin="unpolarized")
    disp_spec, gcp_spec = additive_second_order_specs(graph) or (None, None)
    assert isinstance(disp_spec, D4Spec)
    assert gcp_spec == r2scan3c_gcp()

    bad_d4 = replace(disp_spec, charge_cn_cutoff=10.0)
    bad_d4_graph = replace(
        graph,
        identifier="custom-r2scan-3c-bad-d4",
        primitives=tuple(
            replace(p, specification=bad_d4)
            if isinstance(p, DispersionCorrectionPrimitive)
            else p
            for p in graph.primitives
        ),
    )
    assert additive_second_order_specs(bad_d4_graph) is None
    with pytest.raises(NotImplementedError, match="charge_cn_cutoff=25.0"):
        NativeD4SecondOrder(bad_d4, [1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])

    bad_gcp = replace(r2scan3c_gcp(), sigma=2.0 * r2scan3c_gcp().sigma)
    bad_gcp_graph = replace(
        graph,
        identifier="custom-r2scan-3c-bad-gcp",
        primitives=tuple(
            replace(p, specification=bad_gcp)
            if isinstance(p, GeometricCounterpoisePrimitive)
            else p
            for p in graph.primitives
        ),
    )
    assert additive_second_order_specs(bad_gcp_graph) is None
    with pytest.raises(NotImplementedError, match="canonical r2SCAN-3c"):
        NativeGcpSecondOrder(bad_gcp, [1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])

    with pytest.raises(ValueError, match="supported r2SCAN-3c element domain"):
        NativeGcpSecondOrder(
            r2scan3c_gcp(),
            [4294967297, 1],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
        )


def test_stability_report_serialization() -> None:
    """StabilityReport exposes convenience flags and strictly JSON-safe to_dict()."""
    ch_int = StabilityChannelResult(
        channel="internal",
        transition="RKS->RKS",
        status="certified_stable",
        lowest_eigenvalue=0.45,
        residual_norm=0.0,
        total_rotation_dim=4,
        searched_subspace_dim=4,
        hessian_actions=4,
        full_space_certified=True,
        lowest_eigenvector=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    ch_ext = StabilityChannelResult(
        channel="external",
        transition="RKS->UKS",
        status="unstable",
        lowest_eigenvalue=-0.05,
        residual_norm=1e-10,
        total_rotation_dim=4,
        searched_subspace_dim=4,
        hessian_actions=4,
        full_space_certified=True,
        lowest_eigenvector=np.array([0.0, 1.0, 0.0, 0.0]),
    )
    report = StabilityReport(
        method="pbe-rks",
        reference_kind="rks",
        internal=ch_int,
        external=ch_ext,
        elapsed_seconds=0.012,
    )
    assert report.is_internally_stable is True
    assert report.is_externally_stable is False
    assert report.has_instability is True
    assert report.all_certified_stable is False
    payload = report.to_dict(include_eigenvectors=True)
    serialized = json.dumps(payload, allow_nan=False)
    assert "RKS->UKS" in serialized
    assert payload["has_instability"] is True


# ---------------------------------------------------------------------------
# Native C++ Davidson C ABI direct tests
# ---------------------------------------------------------------------------


@_requires_native_stability
def test_native_davidson_c_abi_empty_stable_and_unstable_exact() -> None:
    """Native C++ solver handles dim=0 and matches exact numpy eigh below complete_space_limit."""
    empty = solve_orbital_stability_davidson(
        np.empty(0, dtype=np.float64),
        lambda v: v,
        channel="internal",
        transition="RHF->RHF",
    )
    assert empty.stable is True
    assert empty.full_space_certified is True
    assert empty.total_rotation_dim == 0
    assert empty.hessian_actions == 0

    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    evals_pos = np.linspace(0.25, 3.0, 12)
    mat_pos = q @ np.diag(evals_pos) @ q.T
    res_pos = solve_orbital_stability_davidson(
        np.diag(mat_pos),
        lambda v: mat_pos @ v,
        channel="internal",
        transition="RKS->RKS",
    )
    assert res_pos.stable is True
    assert res_pos.full_space_certified is True
    assert res_pos.lowest_eigenvalue == pytest.approx(0.25, abs=1e-11)

    evals_neg = np.array(
        [-0.18, 0.10, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    )
    mat_neg = q @ np.diag(evals_neg) @ q.T
    res_neg = solve_orbital_stability_davidson(
        np.diag(mat_neg),
        lambda v: mat_neg @ v,
        channel="external",
        transition="RKS->UKS",
    )
    assert res_neg.unstable is True
    assert res_neg.lowest_eigenvalue == pytest.approx(-0.18, abs=1e-11)
    assert res_neg.lowest_eigenvector is not None
    rayleigh = float(
        res_neg.lowest_eigenvector @ (mat_neg @ res_neg.lowest_eigenvector)
    )
    assert rayleigh == pytest.approx(-0.18, abs=1e-11)


@_requires_native_stability
def test_native_davidson_c_abi_large_space_hidden_instability_and_inconclusive_contract() -> (
    None
):
    """In >60D spaces, Davidson finds hidden negative curvature and never over-certifies."""
    n = 80
    # Construct a block-diagonal operator where the first 40 directions are strictly
    # positive with SMALL diagonal entries (so lowest-diagonal unit seeds land there),
    # while a rotated negative-curvature block hides in the last 40 indices with larger diagonals.
    rng = np.random.default_rng(2026)
    mat = np.diag(
        np.concatenate([np.linspace(0.15, 0.5, 40), np.linspace(1.0, 3.0, 40)])
    )
    q_hi, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    hi_evals = np.linspace(1.0, 3.0, 40)
    hi_evals[0] = -0.22
    mat[40:, 40:] = q_hi @ np.diag(hi_evals) @ q_hi.T

    opts = StabilityCheckOptions(
        internal=True,
        complete_space_limit=60,
        max_subspace_directions=64,
        dense_seed_count=4,
        complement_probe_iterations=12,
    )
    res_neg = solve_orbital_stability_davidson(
        np.diag(mat),
        lambda v: mat @ v,
        channel="internal",
        transition="RKS->RKS",
        options=opts,
    )
    assert res_neg.unstable is True
    assert res_neg.lowest_eigenvalue == pytest.approx(-0.22, abs=1e-5)
    assert res_neg.hessian_actions < n

    # Strictly positive 80D matrix with max_subspace_directions=20 must report
    # inconclusive_subspace_limit (never certified_stable without covering full space).
    pos_diag = np.linspace(0.5, 4.0, n)
    res_inc = solve_orbital_stability_davidson(
        pos_diag,
        lambda v: pos_diag * v,
        channel="internal",
        transition="RKS->RKS",
        options=StabilityCheckOptions(
            internal=True,
            complete_space_limit=60,
            max_subspace_directions=20,
            complement_probe_iterations=2,
        ),
    )
    assert res_inc.status == "inconclusive_subspace_limit"
    assert res_inc.full_space_certified is False
    assert res_inc.stable is False
    assert res_inc.unstable is False


@_requires_native_stability
def test_native_davidson_c_abi_propagates_callback_exception() -> None:
    """Exceptions raised inside the Hessian action callback unwind cleanly into Python."""

    def boom(_vec: np.ndarray) -> np.ndarray:
        raise RuntimeError("synthetic operator failure")

    with pytest.raises(RuntimeError, match="synthetic operator failure"):
        solve_orbital_stability_davidson(
            np.array([1.0, 2.0]),
            boom,
            channel="internal",
            transition="RHF->RHF",
        )


# ---------------------------------------------------------------------------
# End-to-end quantum chemistry tests validated against PySCF
# ---------------------------------------------------------------------------


@_requires_native_stability
@pytest.mark.parametrize(
    ("method", "pyscf_xc"),
    [
        ("rhf", None),
        ("lda-rks", "lda,pw"),
        ("pbe-rks", "pbe"),
        ("pbe0-rks", "pbe0"),
        ("b3lyp-rks", "b3lyp"),
    ],
)
def test_stretched_h2_detects_external_instability_matching_pyscf(
    method: str, pyscf_xc: str | None
) -> None:
    """Stretched H2 (R = 2.5 A) is internally stable and externally RHF/RKS->UHF/UKS unstable."""
    r_bohr = 2.5 * ANGSTROM_TO_BOHR
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r_bohr))]

    kwargs = {
        "method": method,
        "basis": "sto-3g",
        "basis_representation": "cartesian",
        "device": "cpu",
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
        "screening_tolerance": 1e-14,
    }
    if pyscf_xc is not None:
        kwargs["ks_options"] = KsOptions(grid=GridSpec.treutler(3))

    calc = Calculator(**kwargs)
    res = calc.singlepoint(atoms, properties=("energy",), stability_check="both")
    assert res.converged is True
    assert res.stability is not None
    assert res.stability.internal is not None
    assert res.stability.external is not None

    ref_int_eval, ref_int_stable = _pyscf_seeger_pople_lowest_eigenvalue(
        atoms, basis="sto-3g", xc=pyscf_xc, singlet=True
    )
    ref_ext_eval, ref_ext_stable = _pyscf_seeger_pople_lowest_eigenvalue(
        atoms, basis="sto-3g", xc=pyscf_xc, singlet=False
    )

    # Internal channel: certified stable, eigenvalue matches PySCF.
    assert ref_int_stable is True
    assert res.stability.internal.stable is True
    assert res.stability.internal.transition == (
        "RHF->RHF" if pyscf_xc is None else "RKS->RKS"
    )
    assert res.stability.internal.lowest_eigenvalue == pytest.approx(
        ref_int_eval, abs=2e-4
    )

    # External channel: RHF->UHF / RKS->UKS instability detected!
    assert ref_ext_stable is False
    assert res.stability.external.unstable is True
    assert res.stability.external.transition == (
        "RHF->UHF" if pyscf_xc is None else "RKS->UKS"
    )
    assert res.stability.external.lowest_eigenvalue < -1e-2
    assert res.stability.external.lowest_eigenvalue == pytest.approx(
        ref_ext_eval, abs=2e-4
    )
    assert res.stability.has_instability is True
    assert res.stability.all_certified_stable is False


@_requires_native_stability
@pytest.mark.parametrize(
    ("method", "pyscf_xc"),
    [
        ("rhf", None),
        ("pbe-rks", "pbe"),
        ("b3lyp-rks", "b3lyp"),
    ],
)
def test_equilibrium_h2o_is_internally_and_externally_stable_matching_pyscf(
    method: str, pyscf_xc: str | None
) -> None:
    """Equilibrium closed-shell H2O is certified stable in both internal and external channels."""
    atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.757 * ANGSTROM_TO_BOHR, 0.587 * ANGSTROM_TO_BOHR)),
        ("H", (0.0, -0.757 * ANGSTROM_TO_BOHR, 0.587 * ANGSTROM_TO_BOHR)),
    ]
    kwargs = {
        "method": method,
        "basis": "sto-3g",
        "basis_representation": "cartesian",
        "device": "cpu",
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
        "screening_tolerance": 1e-14,
    }
    if pyscf_xc is not None:
        kwargs["ks_options"] = KsOptions(grid=GridSpec.treutler(3))

    calc = Calculator(**kwargs)
    report = calc.check_stability(atoms, internal=True, external=True)
    assert report.all_certified_stable is True
    assert report.has_instability is False
    assert report.internal is not None and report.internal.stable is True
    assert report.external is not None and report.external.stable is True

    ref_int_eval, ref_int_stable = _pyscf_seeger_pople_lowest_eigenvalue(
        atoms, basis="sto-3g", xc=pyscf_xc, singlet=True
    )
    ref_ext_eval, ref_ext_stable = _pyscf_seeger_pople_lowest_eigenvalue(
        atoms, basis="sto-3g", xc=pyscf_xc, singlet=False
    )
    assert ref_int_stable is True and ref_ext_stable is True
    assert report.internal.lowest_eigenvalue == pytest.approx(ref_int_eval, abs=2e-4)
    assert report.external.lowest_eigenvalue == pytest.approx(ref_ext_eval, abs=2e-4)


@_requires_native_stability
def test_c2_singlet_detects_both_internal_and_external_instability_matching_pyscf() -> (
    None
):
    """Singlet C2 (R = 1.2425 A) exhibits both internal RHF->RHF and external RHF->UHF instabilities."""
    r_bohr = 1.2425 * ANGSTROM_TO_BOHR
    atoms = [("C", (0.0, 0.0, 0.0)), ("C", (0.0, 0.0, r_bohr))]
    calc = Calculator(
        method="rhf",
        basis="sto-3g",
        basis_representation="cartesian",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    report = calc.check_stability(atoms, internal=True, external=True)
    assert report.internal is not None and report.external is not None

    ref_int_eval, ref_int_stable = _pyscf_seeger_pople_lowest_eigenvalue(
        atoms, basis="sto-3g", xc=None, singlet=True
    )
    ref_ext_eval, ref_ext_stable = _pyscf_seeger_pople_lowest_eigenvalue(
        atoms, basis="sto-3g", xc=None, singlet=False
    )
    assert ref_int_stable is False and ref_ext_stable is False
    assert report.internal.unstable is True
    assert report.external.unstable is True
    assert report.internal.lowest_eigenvalue == pytest.approx(ref_int_eval, abs=2e-4)
    assert report.external.lowest_eigenvalue == pytest.approx(ref_ext_eval, abs=2e-4)


@_requires_native_stability
def test_default_behavior_unaffected_and_switch_overrides() -> None:
    """Default Calculator runs skip Davidson stability with unchanged energy and stability=None."""
    r_bohr = 2.5 * ANGSTROM_TO_BOHR
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r_bohr))]

    default_calc = Calculator(
        method="rhf",
        basis="sto-3g",
        basis_representation="cartesian",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    res_default = default_calc.singlepoint(atoms, properties=("energy",))
    assert res_default.stability is None

    # Per-call opt-in without mutating calculator default.
    res_opt_in = default_calc.singlepoint(
        atoms, properties=("energy",), stability_check="external"
    )
    assert math.isclose(res_opt_in.energy, res_default.energy, abs_tol=1e-12)
    assert res_opt_in.stability is not None
    assert res_opt_in.stability.internal is None
    assert res_opt_in.stability.external is not None
    assert res_opt_in.stability.external.unstable is True

    # Calculator-level opt-in with per-call opt-out.
    enabled_calc = Calculator(
        method="rhf",
        basis="sto-3g",
        basis_representation="cartesian",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        stability_check="both",
    )
    res_both = enabled_calc.singlepoint(atoms, properties=("energy",))
    assert res_both.stability is not None
    assert res_both.stability.internal is not None
    assert res_both.stability.external is not None
    assert res_both.stability.external.unstable is True

    res_disabled = enabled_calc.singlepoint(
        atoms, properties=("energy",), stability_check=False
    )
    assert res_disabled.stability is None


@_requires_native_stability
def test_uhf_internal_stability_and_external_rejection() -> None:
    """UHF supports internal UHF->UHF stability and rejects external RKS->UKS requests."""
    r_bohr = 2.5 * ANGSTROM_TO_BOHR
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r_bohr))]
    calc = Calculator(
        method="uhf",
        basis="sto-3g",
        basis_representation="cartesian",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    # Triplet H2 (M_S = 1 -> 2 alpha, 0 beta) in minimal sto-3g has 0 alpha vir, 2 beta vir -> empty rotation space.
    report = calc.check_stability(atoms, multiplicity=3, internal=True, external=False)
    assert report.reference_kind == "uhf"
    assert report.internal is not None
    assert report.internal.transition == "UHF->UHF"
    assert report.internal.stable is True

    with pytest.raises(ValueError, match="closed-shell restricted"):
        calc.check_stability(atoms, multiplicity=3, internal=False, external=True)
