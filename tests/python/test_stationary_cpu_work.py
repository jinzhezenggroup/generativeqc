"""Independent CPU work admission counts and native capacity contract tests."""

import ctypes
import typing
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import _native
from generativeqc._cpu_force_resources import CPU_FORCE_HOST_CAP, cpu_force_inventory
from generativeqc._stationary_cpu import _admit_work
from generativeqc_compiler.method import resolve_method


def inputs(*, ecp: bool = True) -> tuple[typing.Any, typing.Any, tuple[int, ...]]:
    # Unequal contraction sizes catch AO-count and unique-primitive substitutes.
    counts = (1, 2, 3)
    rows = np.zeros((3, 16))
    rows[:, 2], rows[:, 3] = counts, 1
    basis = SimpleNamespace(
        natom=3,
        nao=3,
        nprimitive=sum(counts),
        shells=(),
        packed=np.concatenate((np.zeros(9 + 2 * sum(counts)), rows.ravel())),
    )
    state = SimpleNamespace(
        grid=SimpleNamespace(points=range(11)),
        _source=SimpleNamespace(
            hamiltonian="scalar-semilocal-ecp" if ecp else "all-electron",
            ecp_cores=(10, 0, 10),
            ecp_terms=(1, 2),
        ),
    )
    return state, basis, counts


def admit(
    state: typing.Any, basis: typing.Any, execution: str = "native", **kwargs: int
) -> dict[str, int]:
    limits = {
        "max_primitive_records": 2_000_000,
        "max_grid_points": 1_000_000,
        "max_grid_pair_visits": 100_000_000,
        "max_ecp_pair_samples": 100_000_000,
    }
    limits.update(kwargs)
    return _admit_work(state, basis, execution, 4, **limits)


@pytest.mark.parametrize("execution", ["native", "reference"])
def test_work_counts_follow_contractions_and_both_provider_grids(
    execution: str,
) -> None:
    state, basis, counts = inputs()
    work = admit(state, basis, execution)
    # Explicitly enumerate primitive tuples for every public AO pair/quartet.
    records = 3  # distinct nuclear pairs
    for rank, repeats in ((2, 5), (4, 1)):
        for aos in product(range(3), repeat=rank):
            records += repeats * sum(
                1 for _ in product(*(range(counts[a]) for a in aos))
            )
    assert work["primitive_record_bound"] == records
    assert work["grid_pair_work_bound"] == (75 if execution == "native" else 378)
    # Independent literal prescription. Native tests separately compare both
    # generated production grids with the retained pre-migration CPU oracle.
    grids = ((160, 32), (224, 44))
    expected = 0
    for radial, polar in grids:
        for _center in (0, 2):
            for a in range(3):
                for _b in range(a + 1):
                    expected += int(radial) * int(polar) * (2 * int(polar))
    assert work["ecp_quadrature_pair_samples"] == expected
    assert admit(state, basis, execution, max_ecp_pair_samples=expected) == work | {
        "ecp_pair_sample_budget": expected
    }
    with pytest.raises(ValueError, match="ECP.*work budget"):
        admit(state, basis, execution, max_ecp_pair_samples=expected - 1)


def test_hybrid_admission_counts_exact_exchange_eri_derivative_pass() -> None:
    state, basis, counts = inputs(ecp=False)
    semilocal = admit(state, basis)["primitive_record_bound"]
    state._source.method_ir = SimpleNamespace(full_range_exact_exchange=0.25)
    hybrid = admit(state, basis)["primitive_record_bound"]
    extra = sum(counts) ** 4
    assert hybrid == semilocal + extra
    with pytest.raises(ValueError, match="primitive work budget"):
        admit(state, basis, max_primitive_records=hybrid - 1)


def test_range_hybrid_admission_counts_each_range_eri_derivative_pass() -> None:
    state, basis, counts = inputs(ecp=False)
    semilocal = admit(state, basis)["primitive_record_bound"]
    state._source.method_ir = resolve_method("CAM-B3LYP", spin="unpolarized")
    rsh = admit(state, basis)["primitive_record_bound"]
    pairs = tuple((first, second) for first in range(3) for second in range(first + 1))
    extra = 2 * sum(
        counts[first] * counts[second] * counts[third] * counts[fourth]
        for index, (first, second) in enumerate(pairs)
        for third, fourth in pairs[: index + 1]
    )
    assert rsh == semilocal + extra
    with pytest.raises(ValueError, match="primitive work budget"):
        admit(state, basis, max_primitive_records=rsh - 1)


def test_all_electron_has_no_ecp_work_or_dense_provider_limit() -> None:
    state, basis, _ = inputs(ecp=False)
    basis.nao = 17
    assert (
        admit(state, basis, max_ecp_pair_samples=1)["ecp_quadrature_pair_samples"] == 0
    )


def test_mixed_df_admission_counts_exact_lr_work_without_direct_primary() -> None:
    state, basis, counts = inputs(ecp=False)
    state._source.method_ir = resolve_method("WB97M-V", spin="unpolarized")
    pairs = tuple((first, second) for first in range(3) for second in range(first + 1))
    expected = 3 + sum(
        counts[first] * counts[second] * counts[third] * counts[fourth]
        for index, (first, second) in enumerate(pairs)
        for third, fourth in pairs[: index + 1]
    )
    work = admit(state, basis, native_fitted_integrals=True)
    assert work["primitive_record_bound"] == expected
    assert work["integral_quartet_passes"] == 1
    assert work["ordered_quartets"] == basis.nao**4
    assert work["nonlocal_pair_evaluations"] == 11**2
    with pytest.raises(ValueError, match="primitive work budget"):
        admit(
            state,
            basis,
            native_fitted_integrals=True,
            max_primitive_records=expected - 1,
        )


def test_multicomponent_work_counts_and_exact_budget() -> None:
    state, basis, counts = inputs()
    rows = basis.packed[-48:].reshape(3, 16)
    components = (1, 2, 3)
    rows[:, 3] = components
    records = 3
    for rank, repeats in ((2, 5), (4, 1)):
        for aos in product(range(3), repeat=rank):
            for _terms in product(*(range(components[a]) for a in aos)):
                records += repeats * sum(
                    1 for _ in product(*(range(counts[a]) for a in aos))
                )
    assert (
        admit(state, basis, max_primitive_records=records)["primitive_record_bound"]
        == records
    )
    with pytest.raises(ValueError, match="primitive work budget"):
        admit(state, basis, max_primitive_records=records - 1)


@pytest.mark.parametrize("components", [0, 4])
def test_unsupported_component_count_rejected(components: int) -> None:
    state, basis, _ = inputs()
    basis.packed[-48:].reshape(3, 16)[0, 3] = components
    with pytest.raises(NotImplementedError, match="Cartesian components"):
        admit(state, basis)


def test_f_shell_rejected_before_work() -> None:
    state, basis, _ = inputs()
    basis.shells = (SimpleNamespace(angular_momentum=3),)
    with pytest.raises(NotImplementedError, match="angular momentum"):
        admit(state, basis)


@pytest.mark.parametrize("invalid", ["tile", "shell", "components"])
def test_component_executor_rejects_invalid_metadata_before_compilation(
    invalid: str, monkeypatch: typing.Any, tmp_path: typing.Any
) -> None:
    from generativeqc import _stationary_cpu_components as module

    _, basis, _ = inputs()
    tile = 1
    if invalid == "tile":
        tile = 0
    elif invalid == "shell":
        basis.shells = (SimpleNamespace(angular_momentum=3),)
    else:
        basis.packed[-48:].reshape(3, 16)[0, 3] = 4

    def forbidden(*args: typing.Any) -> None:
        pytest.fail("invalid component metadata reached source generation")

    monkeypatch.setattr(module, "derivative_sources", forbidden)
    with pytest.raises((ValueError, NotImplementedError)):
        module.ComponentPrimitiveExecutor(basis, tmp_path, tile, None)


@pytest.mark.parametrize(
    "field,value",
    [("nao", 17), ("natom", 9), ("nprimitive", 129), ("ecp_terms", (0,) * 129)],
)
def test_ecp_dense_provider_admits_by_work_not_shape(
    field: str, value: typing.Any
) -> None:
    state, basis, _ = inputs()
    # Preserve the packed AO rows when changing header dimensions.
    rows = basis.packed[-48:]
    setattr(state._source if field == "ecp_terms" else basis, field, value)
    basis.packed = np.concatenate(
        (np.zeros(3 * basis.natom + 2 * basis.nprimitive), rows)
    )
    # Quote the metadata independently of the primitive schedule. Raise the
    # explicit ECP work allowance for the wider two-core AO case.
    if field == "ecp_terms":
        state._source.ecp_terms = range(600_000)
        with pytest.raises(ValueError, match="radial term work budget"):
            admit(state, basis, max_ecp_pair_samples=400_000_000)
    else:
        work = admit(state, basis, max_ecp_pair_samples=400_000_000)
        assert work["ecp_radial_term_visit_bound"] == 2 * 384 * len(
            state._source.ecp_terms
        )


def test_cpu_numeric_inventory_covers_provider_arrays_and_export_copies() -> None:
    _, basis, _ = inputs()
    inventory = cpu_force_inventory(basis, grid_points=11, ecp_terms=2)
    # Independently enumerate CPU's peak refined-grid storage, retaining both
    # coarse and fine derivatives plus sphere vector growth, AO and projections.
    n, a, q = basis.nao, basis.natom, 2 * 44**2
    provider = 2 * (2 * n**2 + 2 * 3 * a * n**2) * 8
    provider += 2 * q * (3 + 1 + 16) * 8 + n * q * 4 * 8 + n * 16 * 4 * 8
    assert inventory["ecp_provider"] >= provider
    assert inventory["ecp_export_and_contraction"] >= 4 * 6 * a * n**2 * 8
    assert sum(inventory.values()) < CPU_FORCE_HOST_CAP
    huge = cpu_force_inventory(basis, grid_points=1_000_000, ecp_terms=2)
    assert sum(huge.values()) > CPU_FORCE_HOST_CAP
    with pytest.raises(ValueError, match="grid point work"):
        cpu_force_inventory(basis, grid_points=1_000_001, ecp_terms=2)


@pytest.mark.parametrize(
    "field,limit", [("nao", 16), ("natom", 8), ("nprimitive", 128), ("ecp_terms", 128)]
)
def test_cpu_ecp_force_inventory_accounts_for_dimensions_past_old_limits(
    field: str, limit: int
) -> None:
    _, basis, _ = inputs()
    options = {"grid_points": 11, "ecp_terms": 2}
    if field == "ecp_terms":
        options[field] = limit
    else:
        setattr(basis, field, limit)
    at_limit = cpu_force_inventory(basis, **options)
    if field == "ecp_terms":
        options[field] += 1
    else:
        setattr(basis, field, limit + 1)
    wider = cpu_force_inventory(basis, **options)
    assert wider["ecp_provider"] >= at_limit["ecp_provider"] > 0
    assert sum(at_limit.values()) < sum(wider.values()) < CPU_FORCE_HOST_CAP


def test_cpu_force_inventory_accounts_retained_rsh_range_plans() -> None:
    _, basis, _ = inputs(ecp=False)
    basis.shells = (
        SimpleNamespace(angular_momentum=0),
        SimpleNamespace(angular_momentum=1),
    )
    semilocal = cpu_force_inventory(
        basis, grid_points=11, ecp_terms=0, primitive_tile=128
    )
    rsh = cpu_force_inventory(
        basis,
        grid_points=11,
        ecp_terms=0,
        primitive_tile=128,
        range_exchange_sources=2,
    )
    assert rsh["range_exchange_providers"] == 2 * (
        (256 << 10) + 8 * (12 + 3 * basis.natom) + 4**4 * (128 * 224 + 3 * 13 * 8 + 224)
    )
    assert rsh["range_exchange_providers"] > semilocal["range_exchange_providers"] == 0
    assert sum(rsh.values()) < CPU_FORCE_HOST_CAP


@pytest.mark.parametrize("sources", (-1, 3))
def test_cpu_force_inventory_rejects_unqualified_range_source_count(
    sources: int,
) -> None:
    _, basis, _ = inputs(ecp=False)
    with pytest.raises(ValueError, match="range-exchange source count"):
        cpu_force_inventory(
            basis, grid_points=11, ecp_terms=0, range_exchange_sources=sources
        )


def test_cpu_force_inventory_requires_the_selected_owner() -> None:
    _, basis, _ = inputs(ecp=False)
    with pytest.raises(NotImplementedError, match="lacks the CPU force inventory"):
        cpu_force_inventory(
            basis, grid_points=11, ecp_terms=0, library=SimpleNamespace()
        )


def test_cpu_force_inventory_overflow_does_not_publish_partial_blocks() -> None:
    _, basis, _ = inputs(ecp=False)
    owner = _native.load_library(device="cpu")
    with pytest.raises(ValueError, match="capacity overflow"):
        cpu_force_inventory(
            basis, grid_points=11, ecp_terms=0, integral_terms=1 << 57, library=owner
        )
    query = owner.generativeqc_resource_ks_cpu_compat_force_inventory_v1
    marker = tuple(range(1, 10))
    output = (ctypes.c_uint64 * len(marker))(*marker)
    assert (
        query(
            1 << 34,  # Squaring a fitted AO extent of this size would wrap size_t.
            3,
            6,
            11,
            0,
            0,
            1,
            256,
            128,
            32,
            0,
            1,
            0,
            9,
            224,
            output,
            len(output),
        )
        == 6  # Native capacity overflow, not rejection by the old shape gate.
    )
    assert tuple(output) == marker


@pytest.mark.parametrize("angular", (2, 3))
def test_mixed_df_admits_df_shells_with_constant_range_capacity(angular: int) -> None:
    state, basis, counts = inputs(ecp=False)
    state._source.method_ir = resolve_method("WB97M-V", spin="unpolarized")
    basis.shells = (SimpleNamespace(angular_momentum=angular),)
    basis.packed[-48:].reshape(3, 16)[:, 3] = (1, 2, 3)
    pairs = tuple((first, second) for first in range(3) for second in range(first + 1))
    expected = 3 + sum(
        counts[first]
        * (first + 1)
        * counts[second]
        * (second + 1)
        * counts[third]
        * (third + 1)
        * counts[fourth]
        * (fourth + 1)
        for index, (first, second) in enumerate(pairs)
        for third, fourth in pairs[: index + 1]
    )
    work = admit(state, basis, native_fitted_integrals=True)
    assert work["primitive_record_bound"] == expected
    assert work["range_exchange_canonical_quartets"] == 21
    inventory = cpu_force_inventory(
        basis,
        grid_points=11,
        ecp_terms=0,
        native_fitted_integrals=True,
        range_exchange_sources=1,
    )
    assert inventory["component_dispatch"] == 0
    assert inventory["range_exchange_providers"] == (256 << 10) + 8 * (
        12 + 3 * basis.natom
    )
    assert sum(inventory.values()) < CPU_FORCE_HOST_CAP
    basis.nao = 64
    previous = cpu_force_inventory(
        basis, grid_points=11, ecp_terms=0, native_fitted_integrals=True
    )
    basis.nao, basis.natom, basis.nprimitive = 65, 9, 129
    wider = cpu_force_inventory(
        basis, grid_points=11, ecp_terms=0, native_fitted_integrals=True
    )
    assert sum(previous.values()) < sum(wider.values()) < CPU_FORCE_HOST_CAP


def test_mixed_df_rejects_g_shells_before_derivative_execution() -> None:
    state, basis, _ = inputs(ecp=False)
    basis.shells = (SimpleNamespace(angular_momentum=4),)
    with pytest.raises(NotImplementedError, match="angular momentum"):
        admit(state, basis, native_fitted_integrals=True)
    with pytest.raises(NotImplementedError, match="angular momentum"):
        cpu_force_inventory(
            basis, grid_points=11, ecp_terms=0, native_fitted_integrals=True
        )
