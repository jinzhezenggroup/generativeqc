"""Public Cell/PBC API contract, periodic metadata, and fail-closed admission tests."""

from __future__ import annotations

import contextlib
import json
import typing

import generativeqc
import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell, MethodCapabilities, Result
from generativeqc.batch import BatchItemResult, PreparedBatch
from generativeqc.periodic import (
    KPointSampling,
    OccupationMetadata,
    PeriodicCapabilities,
    PeriodicMetadata,
    StressConvention,
    _normalize_finite_systems,
)
from generativeqc.precision_policy import PrecisionCalculator


def _sample_cell() -> Cell:
    lattice = np.array(
        [
            [5.0, 0.0, 0.0],
            [0.5, 6.0, 0.0],
            [0.2, 0.3, 7.0],
        ],
        dtype=np.float64,
    )
    atoms = [
        ("Si", (0.0, 0.0, 0.0)),
        Atom(14, (5.7, -0.4, 7.2)),
    ]
    return Cell(atoms=atoms, lattice=lattice, pbc=(True, True, True))


def test_public_cell_exports_and_detaches_inputs() -> None:
    assert generativeqc.Cell is Cell
    lattice = np.array([[4.0, 0.0, 0.0], [0.5, 5.0, 0.0], [0.0, 0.2, 6.0]])
    positions = np.array([[0.0, 0.0, 0.0], [4.5, -0.5, 6.5]])
    pbc = [True, True, True]
    cell = Cell(
        atoms=[("O", positions[0]), (1, positions[1])],
        lattice=lattice,
        pbc=pbc,  # type: ignore[arg-type]
        charge=0,
        multiplicity=2,
    )
    original_identity = cell.identity
    lattice[0, 0] = 99.0
    positions[1, 0] = -42.0
    pbc[0] = False

    assert cell.identity == original_identity
    assert cell.atomic_numbers == (8, 1)
    assert cell.spin == 1
    assert cell.volume == pytest.approx(120.0)
    assert cell.pbc == (True, True, True)
    assert cell.units == "Bohr"
    # Unwrapped Cartesian positions and atom order are preserved verbatim.
    np.testing.assert_allclose(cell.positions[1], [4.5, -0.5, 6.5], atol=0, rtol=0)

    # Returned arrays are detached copies.
    pos_copy = cell.positions
    pos_copy[0, 0] = 123.0
    assert cell.positions[0, 0] == 0.0
    lat_copy = cell.lattice_matrix
    lat_copy[0, 0] = 123.0
    assert cell.lattice_matrix[0, 0] == 4.0
    recip = cell.reciprocal_lattice
    np.testing.assert_allclose(
        cell.lattice_matrix @ recip.T, 2.0 * np.pi * np.eye(3), atol=2e-15, rtol=1e-14
    )
    recip[0, 0] = 999.0
    np.testing.assert_allclose(
        cell.lattice_matrix @ cell.reciprocal_lattice.T,
        2.0 * np.pi * np.eye(3),
        atol=2e-15,
        rtol=1e-14,
    )


def test_cell_is_intentionally_non_iterable() -> None:
    cell = _sample_cell()
    with pytest.raises(TypeError):
        list(cell)  # type: ignore[call-overload]


def test_cell_from_fractional_and_coordinate_transforms() -> None:
    lattice = np.array([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.5, 6.0]])
    cell = Cell.from_fractional(
        atoms=[("H", (0.25, 0.5, 0.75)), ("H", (-0.25, 1.5, 2.25))],
        lattice=lattice,
        charge=0,
        multiplicity=1,
    )
    expected = np.array([[0.25, 0.5, 0.75], [-0.25, 1.5, 2.25]]) @ lattice
    np.testing.assert_allclose(cell.positions, expected, atol=1e-14, rtol=0)

    # Single vector and batch (N, 3) transforms round-trip.
    frac_single = cell.cartesian_to_fractional(expected[0])
    np.testing.assert_allclose(frac_single, [0.25, 0.5, 0.75], atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        cell.fractional_to_cartesian(frac_single), expected[0], atol=1e-14, rtol=0
    )

    frac_batch = cell.cartesian_to_fractional(expected)
    np.testing.assert_allclose(
        frac_batch, [[0.25, 0.5, 0.75], [-0.25, 1.5, 2.25]], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        cell.fractional_to_cartesian(frac_batch), expected, atol=1e-14, rtol=0
    )

    wrapped_frac = cell.wrap_fractional(frac_batch)
    np.testing.assert_allclose(
        wrapped_frac, [[0.25, 0.5, 0.75], [0.75, 0.5, 0.25]], atol=1e-14, rtol=0
    )
    wrapped_cart = cell.wrap_cartesian(expected)
    np.testing.assert_allclose(wrapped_cart, wrapped_frac @ lattice, atol=1e-14, rtol=0)
    # Explicit wrapping never mutates stored unwrapped positions.
    np.testing.assert_allclose(cell.positions, expected, atol=1e-14, rtol=0)

    offsets = cell.lattice_image_offsets(6.5)
    assert (0, 0, 0) in offsets
    assert offsets == cell.periodic_cell.lattice_image_offsets(6.5)


def test_cell_generation_invalidation_and_scaling_semantics() -> None:
    cell = _sample_cell()
    same_geom = cell.with_positions(cell.positions)
    assert same_geom.identity == cell.identity
    assert same_geom.geometry_identity == cell.geometry_identity
    assert same_geom.cell_identity == cell.cell_identity
    assert same_geom.geometry_generation == 1
    assert same_geom.cell_generation == 0
    assert same_geom.prepared_identity != cell.prepared_identity

    new_lattice = cell.lattice_matrix * 1.1
    unscaled = cell.with_lattice(new_lattice, scale_positions=False)
    np.testing.assert_allclose(unscaled.positions, cell.positions, atol=0, rtol=0)
    assert unscaled.geometry_identity == cell.geometry_identity
    assert unscaled.cell_identity != cell.cell_identity
    assert unscaled.geometry_generation == 0
    assert unscaled.cell_generation == 1

    scaled = cell.with_lattice(new_lattice, scale_positions=True)
    np.testing.assert_allclose(
        scaled.cartesian_to_fractional(scaled.positions),
        cell.cartesian_to_fractional(cell.positions),
        atol=1e-14,
        rtol=0,
    )
    assert scaled.geometry_generation == 1
    assert scaled.cell_generation == 1
    assert scaled.cell_identity == unscaled.cell_identity
    assert scaled.geometry_identity != cell.geometry_identity

    payload = scaled.to_payload()
    assert json.loads(json.dumps(payload))["identity"] == scaled.identity


@pytest.mark.parametrize(
    "pbc",
    [
        (True, True, False),
        (True, False, False),
        (False, False, False),
        (False, True, True),
    ],
)
def test_partial_periodicity_is_rejected_not_coerced(
    pbc: tuple[bool, bool, bool],
) -> None:
    with pytest.raises(NotImplementedError, match="3-D periodicity"):
        Cell(atoms=[("H", (0.0, 0.0, 0.0))], lattice=np.eye(3) * 5.0, pbc=pbc)


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"atoms": [], "lattice": np.eye(3) * 5.0}, ValueError, "at least one atom"),
        ({"atoms": "H", "lattice": np.eye(3) * 5.0}, TypeError, "iterable of atoms"),
        (
            {"atoms": [(True, (0.0, 0.0, 0.0))], "lattice": np.eye(3) * 5.0},
            TypeError,
            "boolean",
        ),
        (
            {"atoms": [("H", (1.0 + 1.0j, 0.0, 0.0))], "lattice": np.eye(3) * 5.0},
            ValueError,
            "must be real",
        ),
        (
            {
                "atoms": [("H", (0.0, 0.0, 0.0))],
                "lattice": np.diag([-5.0, 5.0, 5.0]),
            },
            ValueError,
            "right-handed",
        ),
        (
            {"atoms": [("H", (0.0, 0.0, 0.0))], "lattice": np.zeros((3, 3))},
            ValueError,
            "nonsingular",
        ),
        (
            {
                "atoms": [("H", (0.0, 0.0, 0.0))],
                "lattice": np.eye(3) * 5.0,
                "units": "Angstrom",
            },
            ValueError,
            "Bohr",
        ),
        (
            {
                "atoms": [("H", (0.0, 0.0, 0.0))],
                "lattice": np.eye(3) * 5.0,
                "pbc": (1, 1, 1),
            },
            TypeError,
            "three booleans",
        ),
        (
            {
                "atoms": [("H", (0.0, 0.0, 0.0))],
                "lattice": np.eye(3) * 5.0,
                "charge": True,
            },
            TypeError,
            "integer",
        ),
        (
            {
                "atoms": [("H", (0.0, 0.0, 0.0))],
                "lattice": np.eye(3) * 5.0,
                "multiplicity": 0,
            },
            ValueError,
            ">= 1",
        ),
    ],
)
def test_cell_invalid_inputs_fail_closed(
    kwargs: dict[str, object],
    exc: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exc, match=match):
        Cell(**kwargs)  # type: ignore[arg-type]


def test_periodic_metadata_and_capability_contracts() -> None:
    cell = _sample_cell()
    gamma = KPointSampling.gamma()
    assert gamma.mode == "gamma"
    assert gamma.weights == (1.0,)
    assert len(gamma.identity) == 64

    mp = KPointSampling(
        mode="monkhorst_pack",
        mesh=(2, 1, 1),
        kpoints_fractional=((-0.25, 0.0, 0.0), (0.25, 0.0, 0.0)),
        weights=(0.5, 0.5),
    )
    assert mp.identity != gamma.identity

    with pytest.raises(ValueError, match="sum to 1.0"):
        KPointSampling(
            mode="explicit",
            mesh=None,
            kpoints_fractional=((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)),
            weights=(0.4, 0.4),
        )

    occ = OccupationMetadata()
    assert occ.scheme == "fixed"
    assert occ.objective == "internal_energy"
    smeared = OccupationMetadata(
        scheme="fermi_dirac",
        electronic_temperature_k=300.0,
        objective="mermin_free_energy",
        fermi_level_eh=-0.12,
        entropy_contribution_eh=-1e-4,
    )
    assert smeared.to_payload()["objective"] == "mermin_free_energy"

    with pytest.raises(ValueError, match="internal_energy"):
        OccupationMetadata(scheme="fixed", objective="mermin_free_energy")
    with pytest.raises(ValueError, match="requires electronic_temperature_k"):
        OccupationMetadata(scheme="fermi_dirac")

    stress_conv = StressConvention()
    assert stress_conv.units == "Hartree/Bohr^3"
    assert stress_conv.sign_convention == "positive_dE_depsilon"
    with pytest.raises(ValueError, match="stress sign_convention"):
        StressConvention(sign_convention="negative")

    meta = PeriodicMetadata.from_cell(
        cell,
        periodic_backend="cpu",
        kpoints=gamma,
        occupations=occ,
        stress_convention=stress_conv,
    )
    payload = meta.to_payload()
    assert json.loads(json.dumps(payload))["cell_identity"] == cell.cell_identity
    assert payload["periodic_backend"] == "cpu"

    with pytest.raises(ValueError, match="cell_identity"):
        PeriodicMetadata(
            lattice_bohr=cell.lattice,
            volume_bohr3=cell.volume,
            cell_identity="wrong",
            kpoints=gamma,
            occupations=occ,
            periodic_backend="cpu",
        )

    default_caps = PeriodicCapabilities()
    assert not default_caps.supported
    assert default_caps.supported_properties == frozenset()
    assert default_caps.supported_backends == frozenset()

    admitted_caps = PeriodicCapabilities(
        supported=True,
        supported_dimensionalities=frozenset({3}),
        supported_properties=frozenset({"energy", "forces"}),
        supported_backends=frozenset({"cpu"}),
        supports_gamma_only=True,
    )
    assert admitted_caps.to_payload()["supported_properties"] == ["energy", "forces"]

    with pytest.raises(ValueError, match="cannot advertise enabled axes"):
        PeriodicCapabilities(supported=False, supports_gamma_only=True)
    with pytest.raises(ValueError, match="include 'energy'"):
        PeriodicCapabilities(
            supported=True,
            supported_dimensionalities=frozenset({3}),
            supported_properties=frozenset({"forces"}),
            supported_backends=frozenset({"cpu"}),
            supports_gamma_only=True,
        )


def test_finite_records_preserve_defaults_and_zero_periodic_claim() -> None:
    caps = MethodCapabilities(
        method="pbe-rks",
        family="density_functional",
        available=True,
        supports_batch=True,
        supported_properties=frozenset({"energy", "forces"}),
    )
    assert caps.periodic == PeriodicCapabilities()
    assert not caps.periodic.supported

    res = Result(
        energy=-1.0,
        forces=None,
        converged=True,
        iterations=5,
        energy_change=0.0,
        density_rms=0.0,
        executed_backend="cpu",
    )
    assert res.stress is None
    assert res.periodic is None

    item = BatchItemResult(
        index=0,
        status=0,
        status_message="ok",
        energy=-1.0,
        forces=None,
        converged=True,
        iterations=5,
        energy_change=0.0,
        density_rms=0.0,
        executed_backend="cpu",
        bucket_id=0,
        warm_start_used=False,
        warm_start_fallback=False,
    )
    assert item.stress is None
    assert item.periodic is None


def test_single_use_finite_generator_is_not_exhausted_by_periodic_guard() -> None:
    def _gen() -> typing.Iterator[list[tuple[str, tuple[float, float, float]]]]:
        yield [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]
        yield [("He", (0.0, 0.0, 0.0))]

    normalized = _normalize_finite_systems(
        _gen(),
        method_name="rhf",
        capabilities=None,
        operation="PreparedBatch",
    )
    assert len(normalized) == 2
    assert len(normalized[0]) == 2
    assert normalized[1][0].atomic_number == 2


def test_unadmitted_cell_fails_closed_across_calculator_entrypoints() -> None:
    cell = _sample_cell()
    caps = MethodCapabilities(
        method="gfn2-xtb",
        family="semiempirical",
        available=True,
        supports_batch=True,
        supported_properties=frozenset({"energy", "forces"}),
    )

    stub_calc = Calculator.__new__(Calculator)
    stub_calc._method_name = "gfn2-xtb"
    stub_calc._capabilities = caps
    stub_calc._singlepoint_context = None
    stub_calc._device_name = "cpu"
    stub_calc._ks_options = None
    stub_calc._composite_rks_second_order = False

    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc.singlepoint(cell)
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc.singlepoint_components(cell)
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc.estimate_resources([cell])
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc.estimate_resources(cell)
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc.stable_singlepoint(cell)
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc.check_stability(cell)
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc._checked_public_second_order_atoms(
            cell, multiplicity=1, endpoint="hessian"
        )
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_calc._checked_rks_second_order_atoms(cell, multiplicity=1, endpoint="hvp")

    stub_batch = PreparedBatch.__new__(PreparedBatch)
    stub_calc._method = 0
    stub_calc._initial_guess = None
    stub_calc._library = None
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_batch._initialize_batch_systems_and_state(
            calculator=stub_calc,
            systems=[cell],  # type: ignore[list-item]
            charges=None,
            multiplicities=None,
            warm_start=False,
            ks_export=False,
            resource_plan=None,
            host_hessian_workspace_bytes=None,
            _hessian_request=None,
            _resource_properties=None,
        )

    stub_prec = PrecisionCalculator.__new__(PrecisionCalculator)
    stub_prec._options = {"method": "pbe-rks", "device": "cpu"}
    stub_prec._candidate = stub_calc
    stub_prec._fp64_properties = frozenset({"energy"})
    stub_prec._lock = contextlib.nullcontext()
    assert not stub_prec.capabilities.periodic.supported
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_prec.singlepoint(cell)  # type: ignore[arg-type]

    stub_prec._candidate_for = lambda _props: (stub_calc, "fp64", [])  # type: ignore[method-assign]
    with pytest.raises(NotImplementedError, match="periodic Cell execution"):
        stub_prec.prepare_batch([cell])
