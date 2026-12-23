"""Explicit ResourceBudget byte accounting for periodic Cell calculations.

Models host (pageable) and optional CUDA device allocation phases for periodic
Gaussian DFT (RKS/UKS, semilocal, global/screened hybrids, ECPs, and D3/D4
dispersion) and periodic GFN2-xTB without initializing a backend, allocating
scientific tensors, or mutating solver state. Planning delegates budget
feasibility and dominance diagnostics to the native C++ composition engine
(``generativeqc_resource_compose_v1``) via ``resources_planning.plan_resources``.
"""

from __future__ import annotations

import json
import typing

from generativeqc_compiler.common.resources import (
    ResourceCandidate,
    ResourceEstimate,
    ResourceIdentity,
    ResourceRequest,
    byte_product,
    checked_bytes,
)

from .basis import BasisSet
from .periodic import Cell, KPointSampling, OccupationMetadata
from .resources_basis import _basis_shape

_PERIODIC_XC_TILE_POINTS = 2048
_DEFAULT_GRID_RADIAL = 75
_DEFAULT_GRID_POLAR = 14
_DEFAULT_GRID_AZIMUTH = 28


def _gfn2_valence_ao_count(atomic_number: int) -> int:
    """Return the minimal GFN2-xTB valence AO count for an atomic number."""
    if atomic_number <= 2:
        return 1
    if atomic_number <= 10:
        return 4
    return 9


def _basis_ao_and_ecp_counts(
    basis: typing.Any,
    cell: Cell,
    *,
    library: typing.Any,
) -> tuple[int, bool]:
    """Compute exact expanded AO count and ECP presence for a periodic Cell."""
    if isinstance(basis, BasisSet):
        angular: list[int] = []
        primitives: list[int] = []
        has_ecp = False
        for atom in cell.atoms:
            elem = basis.by_element.get(atom.atomic_number)
            if elem is None:
                raise ValueError(
                    f"basis {basis.name!r} has no shells for atomic number {atom.atomic_number}"
                )
            if elem.ecp_core_electrons > 0 or elem.ecp_data:
                has_ecp = True
            for shell in elem.shells:
                angular.append(int(shell.angular_momentum))
                primitives.append(len(shell.exponents))
        shape = _basis_shape(
            angular,
            primitives,
            basis.representation,
            library=library,
        )
        return int(shape["nbf"]), has_ecp
    # Fallback conservative valence-size estimate when basis is a string name not
    # yet expanded into a BasisSet object.
    nbf = sum(
        5 if atom.atomic_number <= 2 else (14 if atom.atomic_number <= 18 else 24)
        for atom in cell.atoms
    )
    return max(1, nbf), False


def _aux_basis_ao_count(
    aux_basis: typing.Any,
    cell: Cell,
    primary_nbf: int,
    *,
    library: typing.Any,
) -> int:
    """Compute auxiliary basis AO count for periodic RS-GDF estimation."""
    if isinstance(aux_basis, BasisSet):
        try:
            naux, _ = _basis_ao_and_ecp_counts(aux_basis, cell, library=library)
            return max(1, naux)
        except ValueError:
            pass
    # Periodic RS-GDF uses an even-tempered / Weigend auxiliary basis typically
    # 3x-4x the primary AO basis dimension.
    return max(primary_nbf, 4 * primary_nbf)


def _grid_points_per_atom(calculator: typing.Any) -> int:
    """Return the configured Becke quadrature point count per atom."""
    ks_options = getattr(calculator, "_ks_options", None)
    grid = None if ks_options is None else getattr(ks_options, "grid", None)
    if grid is not None:
        radial = int(getattr(grid, "radial_points", _DEFAULT_GRID_RADIAL))
        polar = int(getattr(grid, "angular_polar", _DEFAULT_GRID_POLAR))
        azimuth = int(getattr(grid, "angular_azimuth", _DEFAULT_GRID_AZIMUTH))
        return max(1, radial * polar * azimuth)
    return _DEFAULT_GRID_RADIAL * _DEFAULT_GRID_POLAR * _DEFAULT_GRID_AZIMUTH


def _is_gamma_only(kpoints: KPointSampling) -> bool:
    """Return True iff sampling consists solely of the Gamma point (0, 0, 0)."""
    pts = kpoints.kpoints_fractional
    if len(pts) != 1:
        return False
    kx, ky, kz = pts[0]
    return abs(kx) < 1.0e-12 and abs(ky) < 1.0e-12 and abs(kz) < 1.0e-12


def _add_buffer(
    estimates: list[ResourceEstimate],
    *,
    name: str,
    nbytes: int,
    first_phase: int,
    last_phase: int,
    kind: str,
    device_space: str | None,
    host_only: bool = False,
) -> None:
    """Append host pageable and optional CUDA device estimates for one logical buffer."""
    checked = checked_bytes(nbytes, name)
    estimates.append(
        ResourceEstimate(
            name=name,
            bytes=checked,
            space="pageable",
            first_phase=first_phase,
            last_phase=last_phase,
            kind=kind,
        )
    )
    if device_space is not None and not host_only:
        estimates.append(
            ResourceEstimate(
                name=f"{name}_device",
                bytes=checked,
                space=device_space,
                first_phase=first_phase,
                last_phase=last_phase,
                kind=kind,
            )
        )


def _periodic_gfn2_request(
    calculator: typing.Any,
    cells: tuple[Cell, ...],
    *,
    requested_properties: frozenset[str],
    resolved_kpoints: KPointSampling,
    requested_occupations: OccupationMetadata | None,
) -> ResourceRequest:
    """Build a structured ResourceRequest for periodic GFN2-xTB on CPU or CUDA."""
    is_cuda = calculator._device_name == "cuda"
    device_space = f"device:{int(calculator._device_id)}" if is_cuda else None
    compute_forces = "forces" in requested_properties
    compute_stress = "stress" in requested_properties
    diis_history = max(2, int(getattr(calculator, "_diis_history", 8)))

    max_nat = max(len(cell.atoms) for cell in cells)
    max_nbf = max(
        sum(_gfn2_valence_ao_count(atom.atomic_number) for atom in cell.atoms)
        for cell in cells
    )
    total_nat = sum(len(cell.atoms) for cell in cells)

    # Phase 0..2: persistent one-electron overlap/H0 + lattice pair tables.
    one_e_bytes = byte_product(4, max_nbf, max_nbf, 8) + byte_product(
        max_nat, max_nat, 16
    )
    # Phase 1..2: SCF density/Fock/eigenvectors/DIIS scratch.
    scf_bytes = byte_product(4 + diis_history, max_nbf, max_nbf, 8)
    # Phase 1..2: Ewald multipole electrostatics and atomic charges/dipoles/quadrupoles.
    ewald_bytes = byte_product(max_nat, 64) + byte_product(
        max(8, max_nat), max(8, max_nat), 8
    )
    # Phase 2..2: analytic nuclear/stress derivative scratch.
    deriv_bytes = (
        byte_product(max_nbf, max_nbf, 8) + byte_product(3 * max_nat + 9, 8)
        if (compute_forces or compute_stress)
        else 0
    )
    # Phase 2..3: detached caller outputs across all requested cells.
    out_scalars = len(cells)
    if compute_forces:
        out_scalars += 3 * total_nat
    if compute_stress:
        out_scalars += 9 * len(cells)
    output_bytes = byte_product(out_scalars, 8)

    estimates: list[ResourceEstimate] = []
    _add_buffer(
        estimates,
        name="periodic_gfn2_one_electron",
        nbytes=one_e_bytes,
        first_phase=0,
        last_phase=2,
        kind="persistent",
        device_space=device_space,
    )
    _add_buffer(
        estimates,
        name="periodic_gfn2_scf_state",
        nbytes=scf_bytes,
        first_phase=1,
        last_phase=2,
        kind="workspace",
        device_space=device_space,
    )
    _add_buffer(
        estimates,
        name="periodic_gfn2_multipole_ewald",
        nbytes=ewald_bytes,
        first_phase=1,
        last_phase=2,
        kind="workspace",
        device_space=device_space,
    )
    if deriv_bytes:
        _add_buffer(
            estimates,
            name="periodic_gfn2_derivatives",
            nbytes=deriv_bytes,
            first_phase=2,
            last_phase=2,
            kind="workspace",
            device_space=device_space,
        )
    _add_buffer(
        estimates,
        name="periodic_gfn2_outputs",
        nbytes=output_bytes,
        first_phase=2,
        last_phase=3,
        kind="output",
        device_space=device_space,
        host_only=True,
    )

    topology = {
        "batch_size": len(cells),
        "max_atoms": max_nat,
        "max_nbf": max_nbf,
        "kpoint_count": len(resolved_kpoints.kpoints_fractional),
        "kpoint_mode": resolved_kpoints.mode,
        "smeared": requested_occupations is not None,
    }
    provider = "periodic_gfn2_cuda" if is_cuda else "periodic_gfn2_cpu"
    identity = ResourceIdentity(
        method=str(calculator._method_name),
        provider=provider,
        backend=str(calculator._device_name),
        precision="fp64",
        topology=json.dumps(topology, sort_keys=True),
        observables=tuple(sorted(requested_properties)),
        schedule="periodic-gamma-gfn2",
    )
    candidate = ResourceCandidate(
        name=provider,
        mode="resident",
        estimates=tuple(estimates),
        relative_cost=1,
        decisions=(
            ("periodic_family", "gfn2-xtb"),
            ("backend", calculator._device_name),
        ),
    )
    exclusions = (
        ("cuda_driver_context", "cusolver_internal_scratch")
        if is_cuda
        else ("blas_internal_scratch",)
    )
    return ResourceRequest(
        name=provider,
        identity=identity,
        candidates=(candidate,),
        scope_exclusions=exclusions,
    )


def _periodic_dft_request(
    calculator: typing.Any,
    cells: tuple[Cell, ...],
    *,
    requested_properties: frozenset[str],
    resolved_kpoints: KPointSampling,
    requested_occupations: OccupationMetadata | None,
) -> ResourceRequest:
    """Build a structured ResourceRequest for periodic Gaussian DFT on CPU or CUDA."""
    is_cuda = calculator._device_name == "cuda"
    device_space = f"device:{int(calculator._device_id)}" if is_cuda else None
    periodic_caps = calculator._capabilities.periodic
    compute_forces = "forces" in requested_properties
    compute_stress = "stress" in requested_properties
    compute_derivs = compute_forces or compute_stress

    nk = len(resolved_kpoints.kpoints_fractional)
    gamma_only = _is_gamma_only(resolved_kpoints)
    scalar_bytes = 8 if gamma_only else 16
    is_uks = str(calculator._method_name).endswith("-uks")
    spin_channels = 2 if is_uks else 1
    has_exx = bool(periodic_caps.supports_exact_exchange)
    diis_history = max(2, int(getattr(calculator, "_diis_history", 8)))
    df_budget = int(getattr(calculator, "_density_fitting_memory_budget_bytes", 0))

    ks_options = getattr(calculator, "_ks_options", None)
    has_meta_gga = False
    has_dispersion = getattr(calculator, "_dispersion_method_ir", None) is not None or (
        "-d3" in str(calculator._method_name) or "-d4" in str(calculator._method_name)
    )
    if ks_options is not None:
        semilocal = getattr(ks_options.execution_plan, "semilocal", None)
        if semilocal is not None:
            ing = getattr(semilocal.functional, "ingredients", ())
            has_meta_gga = "tau" in ing or "kinetic_energy_density" in ing

    max_nat = 0
    max_nbf = 0
    max_naux = 0
    any_ecp = False
    total_nat = 0
    for cell in cells:
        nat = len(cell.atoms)
        total_nat += nat
        nbf, cell_ecp = _basis_ao_and_ecp_counts(
            calculator._basis, cell, library=calculator._library
        )
        naux = _aux_basis_ao_count(
            calculator._auxiliary_basis, cell, nbf, library=calculator._library
        )
        max_nat = max(max_nat, nat)
        max_nbf = max(max_nbf, nbf)
        max_naux = max(max_naux, naux)
        any_ecp = any_ecp or cell_ecp

    pts_per_atom = _grid_points_per_atom(calculator)
    grid_points = max(1, max_nat * pts_per_atom)
    tile_points = min(grid_points, _PERIODIC_XC_TILE_POINTS)

    # Phase 0..2: 1e Bloch matrices S(k), T(k), V_nuc(k), H_core(k), X(k).
    one_e_bytes = byte_product(5, nk, max_nbf, max_nbf, scalar_bytes)

    # Phase 0..2: RS-GDF auxiliary metric + 3-center L tensors (Coulomb + optional EXX).
    aux_metric_bytes = byte_product(nk, max_naux, max_naux, 16)
    coulomb_3c_bytes = byte_product(nk, max_naux, max_nbf, max_nbf, scalar_bytes)
    exx_3c_bytes = (
        byte_product(nk, nk, max_naux, max_nbf, max_nbf, scalar_bytes) if has_exx else 0
    )
    rsgdf_bytes = aux_metric_bytes + coulomb_3c_bytes + exx_3c_bytes
    if df_budget > 0:
        # Bounded streaming mode still retains at least one k-point 3-center slice
        # plus the auxiliary metric.
        min_rsgdf = aux_metric_bytes + byte_product(
            max_naux, max_nbf, max_nbf, scalar_bytes
        )
        rsgdf_bytes = max(min_rsgdf, min(rsgdf_bytes, df_budget))

    # Phase 1..2: periodic Becke grid coordinates/weights + tiled AO/XC scratch.
    ao_deriv_channels = 10 if compute_derivs else 4
    xc_field_channels = 20 if has_meta_gga else 12
    xc_grid_bytes = (
        byte_product(grid_points, 4, 8)
        + byte_product(tile_points, max_nbf, ao_deriv_channels, scalar_bytes)
        + byte_product(tile_points, xc_field_channels, spin_channels, 8)
    )

    # Phase 1..2: SCF Fock/density/eigenvector/DIIS state across spin & k-points.
    scf_bytes = byte_product(
        spin_channels, 4 + diis_history, nk, max_nbf, max_nbf, scalar_bytes
    )

    # Phase 0..2 (optional): periodic scalar ECP radial/angular projector buffers.
    ecp_bytes = (
        byte_product(max_nbf, nk, 512, 16) + byte_product(max_nbf, nk, 16, 16)
        if any_ecp
        else 0
    )

    # Phase 2..2 (optional): periodic D3/D4 EEQ linear system + pair tables.
    disp_bytes = (
        byte_product(max_nat + 1, max_nat + 1, 8) + byte_product(max_nat, 64)
        if has_dispersion
        else 0
    )

    # Phase 2..2 (optional): energy-weighted density W(k) and derivative contraction scratch.
    deriv_bytes = (
        byte_product(spin_channels, nk, max_nbf, max_nbf, scalar_bytes)
        + byte_product(max_naux, max_nbf, max_nbf, scalar_bytes)
        + byte_product(3 * max_nat + 9, 8)
        if compute_derivs
        else 0
    )

    # Phase 2..3: detached caller outputs.
    out_scalars = len(cells)
    if compute_forces:
        out_scalars += 3 * total_nat
    if compute_stress:
        out_scalars += 9 * len(cells)
    output_bytes = byte_product(out_scalars, 8)

    estimates: list[ResourceEstimate] = []
    _add_buffer(
        estimates,
        name="periodic_dft_one_electron",
        nbytes=one_e_bytes,
        first_phase=0,
        last_phase=2,
        kind="persistent",
        device_space=device_space,
    )
    _add_buffer(
        estimates,
        name="periodic_dft_rsgdf_tensors",
        nbytes=rsgdf_bytes,
        first_phase=0,
        last_phase=2,
        kind="persistent",
        device_space=device_space,
    )
    _add_buffer(
        estimates,
        name="periodic_dft_xc_grid",
        nbytes=xc_grid_bytes,
        first_phase=1,
        last_phase=2,
        kind="workspace",
        device_space=device_space,
    )
    _add_buffer(
        estimates,
        name="periodic_dft_scf_state",
        nbytes=scf_bytes,
        first_phase=1,
        last_phase=2,
        kind="workspace",
        device_space=device_space,
    )
    if ecp_bytes:
        _add_buffer(
            estimates,
            name="periodic_dft_ecp_workspace",
            nbytes=ecp_bytes,
            first_phase=0,
            last_phase=2,
            kind="workspace",
            device_space=device_space,
            host_only=True,
        )
    if disp_bytes:
        _add_buffer(
            estimates,
            name="periodic_dft_dispersion_workspace",
            nbytes=disp_bytes,
            first_phase=2,
            last_phase=2,
            kind="workspace",
            device_space=device_space,
            host_only=True,
        )
    if deriv_bytes:
        _add_buffer(
            estimates,
            name="periodic_dft_derivatives",
            nbytes=deriv_bytes,
            first_phase=2,
            last_phase=2,
            kind="workspace",
            device_space=device_space,
        )
    _add_buffer(
        estimates,
        name="periodic_dft_outputs",
        nbytes=output_bytes,
        first_phase=2,
        last_phase=3,
        kind="output",
        device_space=device_space,
        host_only=True,
    )

    topology = {
        "batch_size": len(cells),
        "max_atoms": max_nat,
        "max_nbf": max_nbf,
        "max_naux": max_naux,
        "grid_points": grid_points,
        "kpoint_count": nk,
        "kpoint_mode": resolved_kpoints.mode,
        "gamma_only": gamma_only,
        "spin_channels": spin_channels,
        "exact_exchange": has_exx,
        "meta_gga": has_meta_gga,
        "ecp": any_ecp,
        "dispersion": has_dispersion,
        "smeared": requested_occupations is not None,
    }
    provider = "periodic_dft_cuda" if is_cuda else "periodic_dft_cpu"
    spin_label = "uks" if is_uks else "rks"
    k_label = "gamma" if gamma_only else f"k{nk}"
    identity = ResourceIdentity(
        method=str(calculator._method_name),
        provider=provider,
        backend=str(calculator._device_name),
        precision="fp64",
        topology=json.dumps(topology, sort_keys=True),
        observables=tuple(sorted(requested_properties)),
        schedule=f"periodic-{k_label}-{spin_label}",
    )
    candidate = ResourceCandidate(
        name=provider,
        mode="resident",
        estimates=tuple(estimates),
        relative_cost=1,
        decisions=(
            ("periodic_family", "density_functional"),
            ("backend", calculator._device_name),
            ("kpoint_mode", resolved_kpoints.mode),
            ("spin", spin_label),
        ),
    )
    exclusions = (
        ("cuda_driver_context", "cublas_cusolver_internal_scratch")
        if is_cuda
        else ("blas_lapack_internal_scratch",)
    )
    return ResourceRequest(
        name=provider,
        identity=identity,
        candidates=(candidate,),
        scope_exclusions=exclusions,
    )


def periodic_resource_request(
    calculator: typing.Any,
    cells: tuple[Cell, ...],
    *,
    charges: tuple[int, ...] | None = None,
    multiplicities: tuple[int, ...] | None = None,
    properties: typing.Iterable[str] | None = None,
    kpoints: KPointSampling | None = None,
    occupations: OccupationMetadata | None = None,
) -> ResourceRequest:
    """Validate periodic admission and construct a structured ResourceRequest.

    Reuses ``Calculator._validate_periodic_request`` so resource dry-runs honor
    the exact same method, backend, spin, charge, k-point, and occupation
    contracts as ``Calculator.singlepoint``.
    """
    if not cells or not all(isinstance(cell, Cell) for cell in cells):
        raise TypeError(
            "periodic resource planning requires one or more Cell instances"
        )
    if properties is None:
        periodic_props = calculator._capabilities.periodic.supported_properties
        resolved_props = frozenset(
            ("energy", "forces") if "forces" in periodic_props else ("energy",)
        )
    else:
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        resolved_props = frozenset(properties)
    if not resolved_props or "energy" not in resolved_props:
        raise ValueError("properties must include 'energy'")

    resolved_kpoints = KPointSampling.gamma() if kpoints is None else kpoints
    requested_occupations = occupations
    for idx, cell in enumerate(cells):
        c_charge = cell.charge if charges is None else charges[idx]
        c_mult = cell.multiplicity if multiplicities is None else multiplicities[idx]
        _, _, resolved_kpoints, requested_occupations, _ = (
            calculator._validate_periodic_request(
                cell,
                charge=c_charge,
                multiplicity=c_mult,
                requested_properties=resolved_props,
                kpoints=kpoints,
                occupations=occupations,
                operation="estimate_resources",
                stability_check=None,
            )
        )

    if calculator._method_name == "gfn2-xtb":
        return _periodic_gfn2_request(
            calculator,
            cells,
            requested_properties=resolved_props,
            resolved_kpoints=resolved_kpoints,
            requested_occupations=requested_occupations,
        )
    return _periodic_dft_request(
        calculator,
        cells,
        requested_properties=resolved_props,
        resolved_kpoints=resolved_kpoints,
        requested_occupations=requested_occupations,
    )


__all__ = ["periodic_resource_request"]
