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
import math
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
_CUDA_PERIODIC_XC_TILE_POINTS = 4096
_CUDA_MAX_DEVICE_AO_CACHE_BYTES = 256 * 1024 * 1024
_DEFAULT_EVEN_TEMPERED_BETA = 2.0

# Exact spherical valence AO counts per element (Z = 1..86) matching
# src/xtb/native/data/parameters/gfn2.hpp (kElements + kShells).
_GFN2_AO_COUNTS: tuple[int, ...] = (
    1,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    9,
    4,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    4,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    4,
    9,
    9,
    9,
    9,
    9,
    9,
    4,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    4,
    9,
    9,
    9,
    9,
    9,
    9,
    4,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    4,
    4,
    4,
    4,
    4,
    9,
    9,
)


def _gfn2_valence_ao_count(atomic_number: int) -> int:
    """Return the exact native GFN2-xTB spherical valence AO count for Z = 1..86."""
    if 1 <= atomic_number <= len(_GFN2_AO_COUNTS):
        return _GFN2_AO_COUNTS[atomic_number - 1]
    raise ValueError(
        f"GFN2-xTB supports elements Z=1..{len(_GFN2_AO_COUNTS)}, got {atomic_number}"
    )


def _resolve_periodic_shells(
    basis: typing.Any,
    cell: Cell,
    *,
    representation: str,
    library: typing.Any,
) -> tuple[tuple[typing.Any, ...], str, bool] | None:
    """Resolve a periodic orbital or auxiliary basis to concrete expanded Shells.

    Returns ``(shells, representation, has_ecp)`` or ``None`` if the basis
    cannot be resolved without guessing.
    """
    from ._api_types import Shell
    from .resources_hf import _resource_basis_snapshot

    selected = basis
    if isinstance(basis, str):
        try:
            selected = _resource_basis_snapshot(basis, representation, library)
        except (FileNotFoundError, KeyError, LookupError, TypeError, ValueError):
            return None

    if isinstance(selected, BasisSet):
        has_ecp = False
        for atom in cell.atoms:
            elem = selected.by_element.get(atom.atomic_number)
            if elem is None:
                raise ValueError(
                    f"basis {selected.name!r} has no shells for atomic number {atom.atomic_number}"
                )
            if elem.ecp_core_electrons > 0 or elem.ecp_data:
                has_ecp = True
        shells = tuple(selected.shells_for(cell.atoms))
        return shells, selected.representation, has_ecp

    if hasattr(selected, "shells_for"):
        shells = tuple(selected.shells_for(cell.atoms))
        mode = getattr(selected, "representation", representation) or representation
        return shells, str(mode), False

    if (
        isinstance(selected, (list, tuple))
        and selected
        and all(isinstance(sh, Shell) for sh in selected)
    ):
        return tuple(selected), representation, False

    return None


def _basis_ao_and_shells(
    basis: typing.Any,
    cell: Cell,
    *,
    representation: str,
    library: typing.Any,
) -> tuple[int, tuple[typing.Any, ...], bool] | None:
    """Compute exact expanded AO count, shells, and ECP flag for a periodic Cell."""
    resolved = _resolve_periodic_shells(
        basis, cell, representation=representation, library=library
    )
    if resolved is None:
        return None
    shells, mode, has_ecp = resolved
    if not shells:
        return None
    angular = tuple(int(sh.angular_momentum) for sh in shells)
    primitives = tuple(len(sh.primitives) for sh in shells)
    shape = _basis_shape(angular, primitives, mode, library=library)
    return int(shape["nbf"]), shells, has_ecp


def _even_tempered_aux_ao_count(
    orbital_shells: tuple[typing.Any, ...],
    cell: Cell,
    *,
    beta: float = _DEFAULT_EVEN_TEMPERED_BETA,
) -> int:
    """Reproduce native ``make_even_tempered_auxiliary_basis`` spherical AO count.

    Mirrors ``src/integrals/periodic_gaussian.cpp:781-885`` so automatic RS-GDF
    auxiliary dimensions match native even-tempered generation for every element
    and orbital exponent range, including single-primitive s bases.
    """
    elem_max_l: dict[int, int] = {}
    elem_bounds: dict[int, dict[int, tuple[float, float]]] = {}
    for sh in orbital_shells:
        atom_idx = int(sh.atom_index)
        z = int(cell.atoms[atom_idx].atomic_number)
        l_val = int(sh.angular_momentum)
        elem_max_l[z] = max(elem_max_l.get(z, 0), l_val)
        l_map = elem_bounds.setdefault(z, {})
        emin, emax = l_map.get(l_val, (math.inf, 0.0))
        for prim in sh.primitives:
            exp_val = float(prim.exponent)
            emin = min(emin, exp_val)
            emax = max(emax, exp_val)
        l_map[l_val] = (emin, emax)

    sqrt_beta = math.sqrt(beta)
    elem_aux_ao: dict[int, int] = {}
    for z, l_map in elem_bounds.items():
        max_aux_l = min(max(2 * elem_max_l[z], 1), 4)
        all_lo = min(2.0 * b[0] for b in l_map.values())
        all_hi = max(2.0 * b[1] for b in l_map.values())
        ao_for_elem = 0
        for aux_l in range(max_aux_l + 1):
            alpha_lo = math.inf
            alpha_hi = 0.0
            for l1, b1 in l_map.items():
                for l2, b2 in l_map.items():
                    if l1 + l2 < aux_l:
                        continue
                    alpha_lo = min(alpha_lo, b1[0] + b2[0])
                    alpha_hi = max(alpha_hi, b1[1] + b2[1])
            if not math.isfinite(alpha_lo) or not (alpha_hi > 0.0):
                alpha_lo = all_lo
                alpha_hi = all_hi
            if not math.isfinite(alpha_lo) or not (alpha_hi > 0.0):
                continue
            start = alpha_lo / sqrt_beta
            stop = alpha_hi * sqrt_beta
            a = start
            guard = 0
            shells_at_l = 0
            while a <= stop * (1.0 + 1.0e-12) and guard < 64:
                shells_at_l += 1
                a *= beta
                guard += 1
            ao_for_elem += shells_at_l * (2 * aux_l + 1)
        elem_aux_ao[z] = ao_for_elem

    return max(1, sum(elem_aux_ao[int(atom.atomic_number)] for atom in cell.atoms))


def _aux_basis_ao_count(
    aux_basis: typing.Any,
    orbital_shells: tuple[typing.Any, ...],
    cell: Cell,
    *,
    representation: str,
    library: typing.Any,
) -> int | None:
    """Compute exact auxiliary basis AO count for periodic RS-GDF estimation."""
    if aux_basis is not None:
        resolved = _basis_ao_and_shells(
            aux_basis, cell, representation=representation, library=library
        )
        if resolved is None:
            return None
        return max(1, resolved[0])
    return _even_tempered_aux_ao_count(orbital_shells, cell)


def _cell_grid_point_count(calculator: typing.Any, cell: Cell) -> int:
    """Return the exact Becke quadrature point count for ``cell``."""
    from generativeqc_compiler.dft.grid import GridSpec

    ks_options = getattr(calculator, "_ks_options", None)
    grid = None if ks_options is None else getattr(ks_options, "grid", None)
    if grid is None:
        grid = GridSpec.treutler(3)
    atomic_numbers = tuple(int(atom.atomic_number) for atom in cell.atoms)
    if hasattr(grid, "point_count"):
        return max(1, int(grid.point_count(atomic_numbers)))
    radial = int(getattr(grid, "radial_points", 75))
    polar = int(getattr(grid, "angular_polar", 14))
    azimuth = int(getattr(grid, "angular_azimuth", 28))
    return max(1, len(atomic_numbers) * radial * polar * azimuth)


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

    one_e_bytes = 0
    scf_bytes = 0
    ewald_bytes = 0
    max_nat = 0
    max_nbf = 0
    total_nat = 0
    for cell in cells:
        nat = len(cell.atoms)
        nbf = sum(_gfn2_valence_ao_count(atom.atomic_number) for atom in cell.atoms)
        max_nat = max(max_nat, nat)
        max_nbf = max(max_nbf, nbf)
        total_nat += nat
        # Native periodic GFN2 batch execution retains a dedicated PeriodicSystemExecution
        # (1e + multipole matrices, SCF/DIIS workspace, and Ewald tables) per cell item.
        one_e_bytes += (
            byte_product(4, nbf, nbf, 8)
            + byte_product(9, nbf, nbf, 8)
            + byte_product(nat, nat, 16)
        )
        scf_bytes += byte_product(4 + diis_history, nbf, nbf, 8)
        ewald_bytes += byte_product(nat, 64) + byte_product(
            max(8, nat), max(8, nat), 18, 8
        )
    # Phase 2..2: analytic nuclear/stress derivative scratch (one active cell at a time).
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
    ks_options = getattr(calculator, "_ks_options", None)
    method_ir = None if ks_options is None else getattr(ks_options, "method_ir", None)
    method_str = str(calculator._method_name)
    is_uks = (
        method_ir is not None and getattr(method_ir, "spin", None) == "polarized"
    ) or method_str.endswith(("-uks", ":uks"))
    spin_channels = 2 if is_uks else 1
    has_exx = bool(periodic_caps.supports_exact_exchange)
    is_hse06 = False
    is_program_xc = False
    if ks_options is not None:
        from .ks import _is_screened_short_range_hse06_plan

        plan = getattr(ks_options, "execution_plan", None)
        if plan is not None:
            is_hse06 = bool(_is_screened_short_range_hse06_plan(plan))
            semilocal = getattr(plan, "semilocal", None)
            if semilocal is not None:
                comps = dict(getattr(semilocal.functional, "components", ()))
                is_curated = (
                    not is_hse06
                    and len(comps) == 2
                    and (
                        (comps.get("GGA_X_PBE") == 1 and comps.get("GGA_C_PBE") == 1)
                        or (
                            comps.get("MGGA_X_R2SCAN") == 1
                            and comps.get("MGGA_C_R2SCAN") == 1
                        )
                        or (
                            has_exx
                            and comps.get("GGA_X_PBE") == 3 / 4
                            and comps.get("GGA_C_PBE") == 1
                        )
                    )
                )
                is_program_xc = not is_hse06 and not is_curated
    # Native periodic DFT routes Gamma UKS, HSE06, and Program functionals through
    # the complex Bloch k-point path (scalar_bytes=16, no real Gamma AO cache).
    uses_real_gamma_path = (
        gamma_only and not is_uks and not is_hse06 and not is_program_xc
    )
    scalar_bytes = 8 if uses_real_gamma_path else 16
    diis_history = max(2, int(getattr(calculator, "_diis_history", 8)))
    df_budget = int(getattr(calculator, "_density_fitting_memory_budget_bytes", 0))

    has_meta_gga = False
    has_dispersion = getattr(calculator, "_dispersion_method_ir", None) is not None or (
        "-d3" in method_str or "-d4" in method_str
    )
    if ks_options is not None:
        semilocal = getattr(ks_options.execution_plan, "semilocal", None)
        if semilocal is not None:
            ing = getattr(semilocal.functional, "ingredients", ())
            has_meta_gga = "tau" in ing or "kinetic_energy_density" in ing

    representation = str(getattr(calculator, "_representation_name", "cartesian"))
    provider = "periodic_dft_cuda" if is_cuda else "periodic_dft_cpu"
    spin_label = "uks" if is_uks else "rks"
    k_label = "gamma" if gamma_only else f"k{nk}"
    exclusions = (
        ("cuda_driver_context", "cublas_cusolver_internal_scratch")
        if is_cuda
        else ("blas_lapack_internal_scratch",)
    )

    max_nat = 0
    max_nbf = 0
    max_naux = 0
    max_grid_points = 1
    any_ecp = False
    total_nat = 0
    cell_grid_nbf: list[tuple[int, int]] = []
    for cell in cells:
        nat = len(cell.atoms)
        total_nat += nat
        orbital_info = _basis_ao_and_shells(
            calculator._basis,
            cell,
            representation=representation,
            library=calculator._library,
        )
        if orbital_info is None:
            identity = ResourceIdentity(
                method=str(calculator._method_name),
                provider=provider,
                backend=str(calculator._device_name),
                precision="fp64",
                topology=json.dumps({"batch_size": len(cells)}, sort_keys=True),
                observables=tuple(sorted(requested_properties)),
                schedule=f"periodic-{k_label}-{spin_label}",
            )
            return ResourceRequest(
                name=provider,
                identity=identity,
                candidates=(),
                scope_exclusions=exclusions,
                unsupported_reason=(
                    f"unable to resolve orbital basis {calculator._basis!r} for periodic resource estimation"
                ),
            )
        nbf, orbital_shells, cell_ecp = orbital_info
        naux = _aux_basis_ao_count(
            calculator._auxiliary_basis,
            orbital_shells,
            cell,
            representation=representation,
            library=calculator._library,
        )
        if naux is None:
            identity = ResourceIdentity(
                method=str(calculator._method_name),
                provider=provider,
                backend=str(calculator._device_name),
                precision="fp64",
                topology=json.dumps({"batch_size": len(cells)}, sort_keys=True),
                observables=tuple(sorted(requested_properties)),
                schedule=f"periodic-{k_label}-{spin_label}",
            )
            return ResourceRequest(
                name=provider,
                identity=identity,
                candidates=(),
                scope_exclusions=exclusions,
                unsupported_reason=(
                    f"unable to resolve auxiliary basis {calculator._auxiliary_basis!r} "
                    "for periodic resource estimation"
                ),
            )
        cell_grid_pts = _cell_grid_point_count(calculator, cell)
        max_nat = max(max_nat, nat)
        max_nbf = max(max_nbf, nbf)
        max_naux = max(max_naux, naux)
        max_grid_points = max(max_grid_points, cell_grid_pts)
        cell_grid_nbf.append((cell_grid_pts, nbf))
        any_ecp = any_ecp or cell_ecp

    grid_points = max_grid_points
    host_tile_points = min(grid_points, _PERIODIC_XC_TILE_POINTS)
    cuda_tile_points = min(grid_points, _CUDA_PERIODIC_XC_TILE_POINTS)

    # Phase 0..2: 1e Bloch matrices S(k), T(k), V_nuc(k), H_core(k), X(k).
    one_e_bytes = byte_product(5, nk, max_nbf, max_nbf, scalar_bytes)

    # Phase 0..2: RS-GDF auxiliary metric + 3-center L tensors (Coulomb + optional EXX).
    # Match native periodic_gaussian.cpp retained byte checks exactly:
    #   Coulomb (Gamma and k-points): 3*naux^2*8 + 2*nk*(nbf*(nbf+1)/2)*naux*8
    #   EXX: (2*nk^2*nbf^2*naux + 2*nq*naux^2)*8 where nq = distinct wrapped (k_m - k_n).
    nbf_pair = max_nbf * (max_nbf + 1) // 2
    aux_metric_bytes = byte_product(3, max_naux, max_naux, 8)
    coulomb_3c_bytes = byte_product(2, nk, nbf_pair, max_naux, 8)
    if has_exx:
        q_diffs: set[tuple[int, int, int]] = set()
        # Reduce each coordinate modulo 1 before differencing (matching native
        # periodic_gaussian.cpp) so extreme finite coordinates like +/-1e308 cannot overflow.
        kpts_mod = tuple(
            (math.fmod(k[0], 1.0), math.fmod(k[1], 1.0), math.fmod(k[2], 1.0))
            for k in resolved_kpoints.kpoints_fractional
        )
        for km in kpts_mod:
            for kn in kpts_mod:
                dq = tuple(
                    round(((km[d] - kn[d]) - math.floor(km[d] - kn[d] + 0.5)) * 1e9)
                    for d in range(3)
                )
                q_diffs.add((dq[0], dq[1], dq[2]))
        nq_exx = max(1, len(q_diffs))
        exx_3c_bytes = byte_product(
            2, nk, nk, max_nbf, max_nbf, max_naux, 8
        ) + byte_product(2, nq_exx, max_naux, max_naux, 8)
    else:
        exx_3c_bytes = 0
    rsgdf_bytes = aux_metric_bytes + coulomb_3c_bytes + exx_3c_bytes
    df_infeasible_reason: str | None = None
    if df_budget > 0 and rsgdf_bytes > df_budget:
        df_infeasible_reason = (
            f"periodic RS-GDF retained tensors require {rsgdf_bytes} bytes, "
            f"exceeding density_fitting_memory_budget_bytes={df_budget}"
        )

    # Phase 1..2: periodic Becke grid coordinates/weights + AO/XC workspace.
    # On CUDA real-Gamma execution, native code caches four full-grid AO buffers per
    # cell when that cell's cache fits kMaxDeviceAoCacheBytes (256 MiB) and otherwise
    # tiles at 4096 points. Evaluate per cell so a smaller cached cell in a batch with
    # a larger tiled cell is never underestimated.
    ao_deriv_channels = 10 if compute_derivs else 4
    xc_field_channels = 20 if has_meta_gga else 12
    xc_grid_host_bytes = (
        byte_product(grid_points, 4, 8)
        + byte_product(host_tile_points, max_nbf, ao_deriv_channels, scalar_bytes)
        + byte_product(host_tile_points, xc_field_channels, spin_channels, 8)
    )
    if is_cuda:
        cuda_ao_bytes = 0
        for c_pts, c_nbf in cell_grid_nbf:
            c_tile_pts = min(c_pts, _CUDA_PERIODIC_XC_TILE_POINTS)
            c_tiled_bytes = byte_product(
                c_tile_pts, c_nbf, ao_deriv_channels, scalar_bytes
            )
            c_full_ao = byte_product(c_pts, c_nbf, 4, 8)
            if uses_real_gamma_path and c_full_ao <= _CUDA_MAX_DEVICE_AO_CACHE_BYTES:
                c_ao_bytes = max(c_full_ao, c_tiled_bytes)
            else:
                c_ao_bytes = c_tiled_bytes
            cuda_ao_bytes = max(cuda_ao_bytes, c_ao_bytes)
        xc_grid_device_bytes = (
            byte_product(grid_points, 4, 8)
            + cuda_ao_bytes
            + byte_product(cuda_tile_points, xc_field_channels, spin_channels, 8)
        )
    else:
        xc_grid_device_bytes = 0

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
        nbytes=xc_grid_host_bytes,
        first_phase=1,
        last_phase=2,
        kind="workspace",
        device_space=device_space,
        host_only=True,
    )
    if device_space is not None:
        estimates.append(
            ResourceEstimate(
                name="periodic_dft_xc_grid_device",
                bytes=checked_bytes(
                    xc_grid_device_bytes, "periodic_dft_xc_grid_device"
                ),
                space=device_space,
                first_phase=1,
                last_phase=2,
                kind="workspace",
            )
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
    return ResourceRequest(
        name=provider,
        identity=identity,
        candidates=(candidate,),
        scope_exclusions=exclusions,
        infeasible_reason=df_infeasible_reason,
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
