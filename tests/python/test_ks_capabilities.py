"""Unit tests for single-authority KS capability and admission helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from generativeqc._ks_capabilities import (
    basis_is_ecp_free,
    classify_cuda_host_range,
    cuda_radial_fock_model,
    fitted_angular_limits,
)
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis


def _point(identifier: str) -> SimpleNamespace:
    return SimpleNamespace(
        plan=SimpleNamespace(method=SimpleNamespace(identifier=identifier))
    )


def test_classify_cuda_host_range_distinguishes_wb97x_rks_and_other_recipes() -> None:
    """WB97X RKS keeps its explicit-auxiliary contract; other host-range recipes generalize."""
    wb97x_rks_df = classify_cuda_host_range(
        libxc_point=_point("WB97X"),
        spin="unpolarized",
        is_cuda_df=True,
        has_dispersion=False,
        has_explicit_auxiliary=True,
        auxiliary_ecp_free=True,
    )
    assert wb97x_rks_df.is_host_range
    assert wb97x_rks_df.is_wb97x_rks
    assert wb97x_rks_df.is_wb97x_df
    assert wb97x_rks_df.is_host_range_df

    wb97x_rks_no_aux = classify_cuda_host_range(
        libxc_point=_point("WB97X"),
        spin="unpolarized",
        is_cuda_df=True,
        has_dispersion=False,
        has_explicit_auxiliary=False,
        auxiliary_ecp_free=False,
    )
    assert wb97x_rks_no_aux.is_wb97x_rks
    assert not wb97x_rks_no_aux.is_wb97x_df
    assert not wb97x_rks_no_aux.is_host_range_df

    wb97x_uks_self_fit = classify_cuda_host_range(
        libxc_point=_point("WB97X"),
        spin="polarized",
        is_cuda_df=True,
        has_dispersion=False,
        has_explicit_auxiliary=False,
        auxiliary_ecp_free=False,
    )
    assert wb97x_uks_self_fit.is_host_range
    assert not wb97x_uks_self_fit.is_wb97x_rks
    assert not wb97x_uks_self_fit.is_wb97x_df
    assert wb97x_uks_self_fit.is_host_range_df

    wb97x_d_rks = classify_cuda_host_range(
        libxc_point=_point("WB97X-D"),
        spin="unpolarized",
        is_cuda_df=True,
        has_dispersion=True,
        has_explicit_auxiliary=True,
        auxiliary_ecp_free=True,
    )
    assert wb97x_d_rks.is_host_range
    assert not wb97x_d_rks.is_wb97x_rks
    assert wb97x_d_rks.is_host_range_df

    ecp_aux_rejected = classify_cuda_host_range(
        libxc_point=_point("CAM-B3LYP"),
        spin="unpolarized",
        is_cuda_df=True,
        has_dispersion=False,
        has_explicit_auxiliary=True,
        auxiliary_ecp_free=False,
    )
    assert not ecp_aux_rejected.is_host_range_df


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    (
        (
            {
                "cpu_fitted": True,
                "automatic_df": False,
                "host_range_df": False,
                "include_forces": True,
            },
            (3, 3),
        ),
        (
            {
                "cpu_fitted": False,
                "automatic_df": False,
                "host_range_df": True,
                "include_forces": True,
            },
            (3, 4),
        ),
        (
            {
                "cpu_fitted": False,
                "automatic_df": True,
                "host_range_df": False,
                "include_forces": True,
            },
            (3, 4),
        ),
        (
            {
                "cpu_fitted": False,
                "automatic_df": False,
                "host_range_df": False,
                "include_forces": True,
            },
            (1, 1),
        ),
        (
            {
                "cpu_fitted": False,
                "automatic_df": False,
                "host_range_df": False,
                "include_forces": False,
            },
            (3, 4),
        ),
    ),
)
def test_fitted_angular_limits(
    kwargs: dict[str, bool], expected: tuple[int, int]
) -> None:
    """Orbital and auxiliary angular limits match the unified DF force/energy contracts."""
    assert fitted_angular_limits(**kwargs) == expected


def test_cuda_radial_fock_model_codes() -> None:
    """Native radial_model codes match c_api_resources.cpp across all range routes."""
    assert (
        cuda_radial_fock_model(
            wb97mv=True,
            gqc_rxn3c=False,
            range_pbe=False,
            wb97x_rks=False,
            host_range_df=False,
            has_range_exchange=True,
        )
        == 1
    )
    assert (
        cuda_radial_fock_model(
            wb97mv=False,
            gqc_rxn3c=False,
            range_pbe=False,
            wb97x_rks=False,
            host_range_df=True,
            has_range_exchange=True,
        )
        == 1
    )
    assert (
        cuda_radial_fock_model(
            wb97mv=False,
            gqc_rxn3c=False,
            range_pbe=False,
            wb97x_rks=False,
            host_range_df=True,
            has_range_exchange=False,
        )
        == 0
    )
    assert (
        cuda_radial_fock_model(
            wb97mv=False,
            gqc_rxn3c=False,
            range_pbe=True,
            wb97x_rks=False,
            host_range_df=False,
            has_range_exchange=True,
        )
        == 2
    )
    assert (
        cuda_radial_fock_model(
            wb97mv=False,
            gqc_rxn3c=False,
            range_pbe=False,
            wb97x_rks=True,
            host_range_df=True,
            has_range_exchange=True,
        )
        == 3
    )


def test_basis_is_ecp_free_checks_explicit_basis_elements() -> None:
    """basis_is_ecp_free rejects None and ECP bases while admitting all-electron bases."""
    import json

    prov = BasisProvenance("unit-test", "1", "CC0-1.0", "0" * 64)
    shell = BasisShell(0, ("1.0",), (("1.0",),))
    ae = BasisSet("ae", (ElementBasis(1, (shell,)),), prov)
    ecp_json = json.dumps(
        [
            {
                "ecp_type": "scalar_ecp",
                "angular_momentum": [0],
                "r_exponents": [2],
                "gaussian_exponents": ["1.0"],
                "coefficients": [["1.0"]],
            }
        ]
    )
    ecp = BasisSet(
        "ecp",
        (ElementBasis(19, (shell,), ecp_core_electrons=10, ecp_data=ecp_json),),
        prov,
    )
    assert not basis_is_ecp_free(None)
    assert basis_is_ecp_free("def2-svp")
    assert basis_is_ecp_free(ae)
    assert not basis_is_ecp_free(ecp)
