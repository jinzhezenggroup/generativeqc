"""Verification tests for the 14 imported simple-dftd3/mctc-gcp profiles."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc_compiler.method.gcp import (
    GCPSpec,
    available_gcp_profiles,
    gcp_spec,
    r2scan3c_gcp,
)

from tools.generativeqc_gcp.reference import (
    evaluate_gcp_profile,
    evaluate_r2scan3c_gcp,
)

METHANOL_Z = (6, 8, 1, 1, 1, 1)
METHANOL_BOHR = (
    (0.0, 0.0, 0.0),
    (2.69, 0.0, 0.0),
    (-0.68, 1.94, 0.0),
    (-0.68, -0.97, 1.68),
    (-0.68, -0.97, -1.68),
    (3.30, 1.70, 0.0),
)


def test_all_fourteen_mctc_gcp_profiles_load_and_preserve_r2scan3c() -> None:
    profiles = available_gcp_profiles()
    assert len(profiles) == 14
    expected = {
        "r2SCAN-3c",
        "PBEh-3c",
        "HSE-3c",
        "HF-3c",
        "DFT/def2-SV(P)",
        "DFT/def2-SVP",
        "DFT/def2-TZVP",
        "DFT/6-31G*",
        "DFT/cc-pVDZ",
        "DFT/aug-cc-pVDZ",
        "HF/def2-SVP",
        "HF/def2-TZVP",
        "HF/6-31G*",
        "HF/MINIS",
    }
    assert set(profiles) == expected
    assert gcp_spec("r2SCAN-3c") == r2scan3c_gcp()
    for name in profiles:
        spec = gcp_spec(name)
        assert isinstance(spec, GCPSpec)
        assert spec.supported_atomic_numbers == tuple(range(1, 19))
        if name in {"r2SCAN-3c", "PBEh-3c", "HSE-3c"}:
            assert spec.damping is True
            assert spec.damping_scale == 4.0
            assert spec.damping_exponent == 6.0
        else:
            assert spec.damping is False


def test_r2scan3c_multi_profile_evaluator_matches_legacy_oracle_exact() -> None:
    ref = evaluate_r2scan3c_gcp(METHANOL_Z, METHANOL_BOHR)
    got = evaluate_gcp_profile("r2SCAN-3c", METHANOL_Z, METHANOL_BOHR)
    assert got.energy == pytest.approx(ref.energy, abs=1e-15, rel=0.0)
    np.testing.assert_allclose(got.gradient, ref.gradient, atol=1e-15, rtol=0.0)


@pytest.mark.parametrize(
    "profile_name",
    [
        "r2SCAN-3c",
        "PBEh-3c",
        "HSE-3c",
        "HF-3c",
        "DFT/def2-SV(P)",
        "DFT/def2-SVP",
        "DFT/def2-TZVP",
        "DFT/6-31G*",
        "DFT/cc-pVDZ",
        "DFT/aug-cc-pVDZ",
        "HF/def2-SVP",
        "HF/def2-TZVP",
        "HF/6-31G*",
        "HF/MINIS",
    ],
)
def test_gcp_profile_analytic_gradient_matches_central_finite_difference(
    profile_name: str,
) -> None:
    result = evaluate_gcp_profile(profile_name, METHANOL_Z, METHANOL_BOHR)
    assert np.isfinite(result.energy)
    # Non-HF3c pure gCP is strictly positive; HF-3c includes negative SRB.
    if profile_name != "HF-3c":
        assert result.energy > 0.0
    grad = np.asarray(result.gradient, dtype=np.float64)
    # Translational invariance: sum of gradients over atoms is zero.
    np.testing.assert_allclose(grad.sum(axis=0), np.zeros(3), atol=1e-14)

    step = 1.0e-5
    coords = np.asarray(METHANOL_BOHR, dtype=np.float64)
    fd = np.zeros_like(coords)
    for atom in range(len(METHANOL_Z)):
        for axis in range(3):
            plus = coords.copy()
            minus = coords.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            e_plus = evaluate_gcp_profile(profile_name, METHANOL_Z, plus).energy
            e_minus = evaluate_gcp_profile(profile_name, METHANOL_Z, minus).energy
            fd[atom, axis] = (e_plus - e_minus) / (2.0 * step)
    np.testing.assert_allclose(grad, fd, atol=1e-9, rtol=1e-7)


def test_gcp_profile_input_validation_and_long_distance_underflow() -> None:
    with pytest.raises(TypeError, match="integers"):
        evaluate_gcp_profile("HF-3c", (6.9,), ((0.0, 0.0, 0.0),))
    with pytest.raises(TypeError, match="integers"):
        evaluate_gcp_profile("HF-3c", (True,), ((0.0, 0.0, 0.0),))

    # Distant H2 pair (1000 bohr) must evaluate cleanly to 0 energy and 0 gradient
    # rather than failing when Slater overlap underflows below FP64.
    far = evaluate_gcp_profile("HF-3c", (1, 1), ((0.0, 0.0, 0.0), (0.0, 0.0, 1000.0)))
    assert far.energy == 0.0
    assert far.gradient == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
