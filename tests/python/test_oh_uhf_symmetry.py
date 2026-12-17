"""Positive and adversarial issue-specific certificate checks (no native solve)."""

from __future__ import annotations

import numpy as np
import pytest

from tools.oh_uhf_symmetry import (
    AO_LABELS,
    axial_rotation,
    certify_oh,
    fit_axial_angle,
    physical_state,
    raw_comparison,
)


def fixture() -> dict:
    # Synthetic algebra fixture; not molecular CPU acceptance evidence.
    s = np.eye(6)
    h = np.diag([-10.0, -5.0, -2.0, -2.0, -1.0, 1.0])
    g = np.zeros((6, 6, 6, 6))
    ref = np.array(
        [
            np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
            np.diag([1.0, 1.0, 1.0, 0.0, 1.0, 0.0]),
        ]
    )
    u = axial_rotation(0.63)[1]
    d = u @ ref @ u.T
    xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.834]]
    e = physical_state(ref, h, g, 8 / 1.834)[1]
    return {
        "coordinates": xyz,
        "ao_labels": AO_LABELS,
        "overlap": s,
        "hcore": h,
        "eri": g,
        "density": d,
        "reference": ref,
        "endpoint_energy": e,
        "reference_energy": e,
        "angle": fit_axial_angle(d, ref),
    }


def test_raw_fail_and_separate_spatial_certificate() -> None:
    f = fixture()
    before = f["density"].copy()
    result = certify_oh(**f)
    assert result["raw"]["status"] == "FAIL"
    assert result["symmetry"]["status"] == "PASS"
    assert np.array_equal(f["density"], before)
    assert result["production_density_modified"] is False
    assert "unresolved" in result["canonical_determinant_policy"]


def test_non_equivalent_integer_state_rejected() -> None:
    f = fixture()
    # Promote an occupied z electron to the H AO: same spin counts/idempotency,
    # stationary for this diagonal algebra fixture, physically different energy.
    f["density"][1, 4, 4] = 0
    f["density"][1, 5, 5] = 1
    result = certify_oh(**f)["symmetry"]
    assert result["status"] == "FAIL"
    assert result["errors"]["electron_count"] < 1e-9
    assert result["errors"]["idempotency"] < 1e-9
    assert "energy" in result["failed_gates"]
    assert "density" in result["failed_gates"]


@pytest.mark.parametrize("term", ["overlap", "hcore", "eri"])
def test_non_symmetric_hamiltonian_cannot_license_rotation(term: str) -> None:
    f = fixture()
    if term == "eri":
        f[term][2, 2, 2, 2] = 0.01
    else:
        f[term][2, 2] += 0.01
    result = certify_oh(**f)["symmetry"]
    assert result["status"] == "FAIL"
    assert f"{term}_invariance" in result["failed_gates"]


def test_separate_spin_rotations_are_not_spatial_equivalence() -> None:
    f = fixture()
    # Give both spins an anisotropic pi block, then rotate them differently.
    # Each spin is a valid stationary integer projector for the synthetic H,
    # but no *single* spatial transformation maps both to this reference.
    f["reference"][0] = np.diag([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    for spin, angle in enumerate((0.27, 0.63)):
        u = axial_rotation(angle)[1]
        f["density"][spin] = u @ f["reference"][spin] @ u.T
    energy = physical_state(f["reference"], f["hcore"], f["eri"], 8 / 1.834)[1]
    f["endpoint_energy"] = f["reference_energy"] = energy
    f["angle"] = fit_axial_angle(f["density"], f["reference"])
    result = certify_oh(**f)
    assert result["symmetry"]["status"] == "FAIL"
    assert "density" in result["symmetry"]["failed_gates"]
    assert result["symmetry"]["errors"]["physical_residual"] < 1e-8


def test_wrong_angle_and_non_axial_geometry_rejected() -> None:
    f = fixture()
    f["angle"] = 0.11
    assert certify_oh(**f)["symmetry"]["status"] == "FAIL"
    f["coordinates"][1][0] = 0.001
    with pytest.raises(ValueError, match="only supports"):
        certify_oh(**f)


def test_nondegenerate_fixture_keeps_strict_raw_gate() -> None:
    s = np.eye(2)
    d = np.array([np.diag([1.0, 0.0])] * 2)
    u = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert raw_comparison(d, d, s)["status"] == "PASS"
    assert raw_comparison(u @ d @ u.T, d, s)["status"] == "FAIL"
    # A two-AO H2 state has no six-AO OH certificate; no equivalence fallback.
    f = fixture()
    f.update(density=d, reference=d, overlap=s, coordinates=[[0, 0, 0], [0, 0, 1.4]])
    with pytest.raises(ValueError, match="only supports"):
        certify_oh(**f)


def test_raw_gate_is_not_relaxed_for_small_errors() -> None:
    s = np.eye(2)
    d = np.zeros((2, 2, 2))
    changed = d.copy()
    changed[0, 0, 0] = 0.99e-7
    assert raw_comparison(changed, d, s)["status"] == "PASS"
    changed[0, 0, 0] = 1.01e-7
    assert raw_comparison(changed, d, s)["status"] == "FAIL"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_fails_closed(bad: float) -> None:
    f = fixture()
    f["density"][0, 0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        certify_oh(**f)


def test_exact_ao_order_and_spd_overlap_required() -> None:
    f = fixture()
    f["ao_labels"] = tuple(reversed(AO_LABELS))
    with pytest.raises(ValueError, match="AO frame"):
        certify_oh(**f)
    f = fixture()
    f["overlap"][0, 0] = -1
    with pytest.raises(ValueError, match="positive definite"):
        certify_oh(**f)
