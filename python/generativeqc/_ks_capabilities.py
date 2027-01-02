"""Single-authority KS capability and admission predicates shared across execution and planning.

Both ``_calculator_execution.py`` (capability discovery) and ``resources_ks.py``
(memory/budget planning) consume these pure functions so CUDA host-range DF
policies, ECP checks, orbital/auxiliary angular limits, and radial Fock model
codes stay synchronized from one authoritative implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .basis import BasisSet


@dataclass(frozen=True)
class CudaHostRangePolicy:
    """Resolved CUDA host-range catalog classification for a KS model."""

    is_host_range: bool
    is_wb97x_rks: bool
    is_wb97x_df: bool
    is_host_range_df: bool


def basis_is_ecp_free(basis: Any) -> bool:
    """Return True when an explicit basis is present and carries no ECP core electrons."""
    return basis is not None and not (
        isinstance(basis, BasisSet)
        and any(element.ecp_core_electrons for element in basis.elements)
    )


def classify_cuda_host_range(
    *,
    libxc_point: Any,
    spin: str,
    is_cuda_df: bool,
    has_dispersion: bool,
    has_explicit_auxiliary: bool,
    auxiliary_ecp_free: bool,
) -> CudaHostRangePolicy:
    """Classify CUDA host-range catalog admission shared by execution and resource planning.

    - ``wb97x_rks`` preserves the dedicated uncorrected restricted WB97X DF
      contract (explicit auxiliary required, independent of
      ``GENERATIVEQC_DF_RANGE_EXCHANGE``).
    - ``host_range_df`` covers all CUDA host-range catalog recipes across RKS/UKS,
      spherical/Cartesian bases, and all-electron shells through ``f``.
    """
    is_host_range = libxc_point is not None
    is_wb97x_rks = (
        libxc_point is not None
        and libxc_point.plan.method.identifier == "WB97X"
        and spin == "unpolarized"
        and not has_dispersion
    )
    is_wb97x_df = is_wb97x_rks and is_cuda_df and has_explicit_auxiliary
    is_host_range_df = (
        is_host_range
        and is_cuda_df
        and (not is_wb97x_rks or has_explicit_auxiliary)
        and (not has_explicit_auxiliary or auxiliary_ecp_free)
    )
    return CudaHostRangePolicy(
        is_host_range=is_host_range,
        is_wb97x_rks=is_wb97x_rks,
        is_wb97x_df=is_wb97x_df,
        is_host_range_df=is_host_range_df,
    )


def fitted_angular_limits(
    *,
    cpu_fitted: bool,
    automatic_df: bool,
    host_range_df: bool,
    include_forces: bool,
) -> tuple[int, int]:
    """Return ``(orbital_limit, auxiliary_limit)`` angular-momentum caps for DF KS plans."""
    if cpu_fitted:
        return (3, 3)
    if automatic_df or host_range_df:
        return (3, 4)
    if include_forces:
        return (1, 1)
    return (3, 4)


def cuda_radial_fock_model(
    *,
    wb97mv: bool,
    gqc_rxn3c: bool,
    range_pbe: bool,
    wb97x_rks: bool,
    host_range_df: bool,
    has_range_exchange: bool,
) -> int:
    """Return the native ``radial_model`` enum code expected by ``c_api_resources.cpp``.

    Codes:
    - ``1``: automatic complete RI-J/K honoring ``GENERATIVEQC_DF_RANGE_EXCHANGE``
      (WB97M-V, GQC-Rxn-3c, and non-WB97X-RKS fitted host-range RSHs).
    - ``2``: range-PBE (defaults to exact LR, honors ``GENERATIVEQC_DF_RANGE_EXCHANGE``).
    - ``3``: WB97X RKS (automatic complete RI-J/K with initial metric refusal fallback).
    - ``0``: no range-separated LR exchange operator.
    """
    if wb97mv or gqc_rxn3c or (host_range_df and has_range_exchange and not wb97x_rks):
        return 1
    if range_pbe:
        return 2
    if wb97x_rks:
        return 3
    return 0
