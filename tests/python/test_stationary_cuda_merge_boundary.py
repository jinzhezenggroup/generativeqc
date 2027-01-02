"""Qualified CUDA meta-GGA must survive parent-branch integration."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, call

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path


def test_qualified_mgga_reaches_native_state_admission(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from generativeqc import _stationary_cuda as runtime

    contract = SimpleNamespace(family="mgga", validate=lambda state: None)

    class StrictContract(runtime.StationaryDerivativeContract):
        # Inherit the real force-policy selection; replace only state validation.
        def __new__(
            cls, identity: object, *, allow_budget_stationarity: bool = False
        ) -> SimpleNamespace:
            assert allow_budget_stationarity is False
            return contract

    monkeypatch.setattr(runtime, "StationaryDerivativeContract", StrictContract)
    state = SimpleNamespace(identity=object(), _source=SimpleNamespace(backend="cpu"))
    with pytest.raises(NotImplementedError, match="requires a native CUDA KS state"):
        runtime.complete_rks_cuda_gradient_diagnostic(
            state, None, compiler=None, cache=tmp_path / "not-created"
        )
    assert not (tmp_path / "not-created").exists()


@pytest.mark.parametrize(
    ("atoms", "selection", "expected"),
    [
        (24, None, False),
        (47, None, False),
        (48, None, True),
        (96, None, True),
        (24, True, True),
        (96, False, False),
    ],
)
def test_phased_becke_policy_defaults_only_in_measured_large_domain(
    atoms: int, selection: bool | None, expected: bool
) -> None:
    from generativeqc import _stationary_cuda_policies as runtime

    assert runtime._resolve_phased_becke_policy(atoms, selection) is expected


@pytest.mark.parametrize(
    "spin,atoms,molecular_radical",
    [("rks", 36, False), ("uks", 35, False), ("uks", 35, True)],
)
def test_primitive_physical_fixture_uses_real_existing_admission(
    spin: str, atoms: int, molecular_radical: bool
) -> None:
    """Dry fixture eligibility is not a replacement for executed GPU selection."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generativeqc import _stationary_cuda_policies as runtime
    from generativeqc_compiler.method.stationary_resources import (
        plan_stationary_cuda_resources,
    )
    from test_global_hybrid_cuda_forces import primitive_physical_cluster

    cluster = primitive_physical_cluster(spin, molecular_radical=molecular_radical)
    assert len(cluster) == atoms
    assert all(symbol == "H" for symbol, _ in cluster)
    assert len({coordinates for _, coordinates in cluster}) == atoms
    assert atoms % 2 == int(spin == "uks")
    assert runtime._AUTO_PHASED_BECKE_MIN_ATOMS == 48
    assert runtime._resolve_phased_becke_policy(atoms, None) is False
    parameters = {
        "atoms": atoms,
        "aos": atoms,
        "primitives": 3 * atoms,
        "points": 256,
        "tasks": 1,
        "spins": 2 if spin == "uks" else 1,
        "sources": 7,
        "budget_bytes": 512 << 20,
        "target": cuda_target_info("sm_120"),
        "cooperative_becke": True,
    }
    baseline = plan_stationary_cuda_resources(**parameters)
    candidate = plan_stationary_cuda_resources(**parameters, becke_primitive=True)
    assert baseline.becke_primitive is False
    assert baseline.phased_becke_bytes == 0
    assert candidate.becke_primitive is True
    assert candidate.phased_becke_bytes > 0
    assert candidate.geometry_lanes == baseline.geometry_lanes == 256


@pytest.mark.parametrize("selection", [0, 1, "auto"])
def test_phased_becke_policy_rejects_non_boolean_explicit_values(
    selection: int | str,
) -> None:
    from generativeqc import _stationary_cuda_policies as runtime

    with pytest.raises(TypeError, match="boolean or None"):
        runtime._resolve_phased_becke_policy(96, selection)


def test_becke_primitive_policy_is_explicit_and_never_promotes_losing_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import _stationary_cuda_policies as runtime

    monkeypatch.delenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", raising=False)
    assert runtime._resolve_becke_primitive_policy() is False
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "coefficients")
    assert runtime._resolve_becke_primitive_policy() is True
    assert runtime._resolve_becke_primitive_policy(False) is False
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "off")
    assert runtime._resolve_becke_primitive_policy() is False
    assert runtime._resolve_becke_primitive_policy(True) is True
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "normalized-adjoints")
    assert runtime._resolve_becke_primitive_policy() == 2
    assert runtime._resolve_becke_primitive_policy(False) is False
    for invalid in (0, 1, "coefficients"):
        with pytest.raises(TypeError, match="boolean or None"):
            runtime._resolve_becke_primitive_policy(invalid)
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "auto")
    with pytest.raises(ValueError, match="primitive mode must be"):
        runtime._resolve_becke_primitive_policy()


def test_becke_zero_seed_override_preserves_legacy_and_rejects_bad_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unspecified diagnostic override must not demand a newer native ABI."""
    from generativeqc import _stationary_cuda_policies as runtime

    monkeypatch.delenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", raising=False)
    assert runtime._resolve_becke_zero_seed_policy() is None
    for mode, expected in (("off", False), ("on", True)):
        monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", mode)
        assert runtime._resolve_becke_zero_seed_policy() is expected
    for invalid in ("auto", "", "0", "1"):
        monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", invalid)
        with pytest.raises(ValueError, match="zero-seed mode"):
            runtime._resolve_becke_zero_seed_policy()


@pytest.mark.parametrize("primitive_abi", [False, True])
@pytest.mark.parametrize("normalized_abi", [False, True])
@pytest.mark.parametrize("primitive_mode", ["coefficients", "normalized-adjoints"])
def test_source_owner_validates_spin_storage_and_packs_ao_indices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    primitive_abi: bool,
    normalized_abi: bool,
    primitive_mode: str,
) -> None:
    from generativeqc import _stationary_cuda_sources as runtime

    names = (
        "stationary_create",
        "stationary_configure_becke",
        "stationary_topology",
        "stationary_reset",
        "stationary_geometry_reset",
        "stationary_tasks",
        "stationary_nuclear",
        "stationary_geometry",
        "stationary_geometry_enqueue",
        "stationary_geometry_external_device",
        "stationary_geometry_external_device_enqueue",
        "stationary_geometry_molecular_enqueue",
        "stationary_geometry_external_device_molecular_enqueue",
        "stationary_geometry_molecular_resident_weights_enqueue",
        "stationary_geometry_external_device_molecular_resident_weights_enqueue",
        "stationary_geometry_drain",
        "stationary_finish",
        "stationary_finish_span",
        "stationary_finish_reduced",
        "stationary_metrics",
        "stationary_destroy",
    )
    library = SimpleNamespace(**{name: MagicMock(return_value=0) for name in names})
    if primitive_abi:
        library.stationary_configure_becke_primitive_v1 = MagicMock(return_value=0)
        library.stationary_becke_primitive_metrics_v1 = MagicMock(return_value=0)
    if normalized_abi:
        library.stationary_configure_becke_normalized_adjoint_v1 = MagicMock(
            return_value=0
        )
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", primitive_mode)
    monkeypatch.setattr(runtime, "file_hash", lambda _path: "binary")
    monkeypatch.setattr(runtime.ct, "CDLL", lambda _path: library)
    monkeypatch.setattr(runtime, "_native_ao_atoms", lambda _basis: np.array([0, 0]))
    primitives = np.array([[1.5, 2.5], [2.0, 3.0]])
    aos = np.array(
        [[0, 0, 1, 1, 0, 0, 0, 0.5], [0, 1, 1, 1, 0, 0, 0, 0.75]],
        dtype=float,
    )
    monkeypatch.setattr(
        runtime,
        "_layout",
        lambda _basis, *, integral_derivatives=True: (
            primitives,
            aos,
            ((("", 0.5),), (("", 0.75),)),
            (("four_center_eri", ("", "", "", "")),),
        ),
    )
    artifact = SimpleNamespace(
        library=tmp_path / "runtime.so", metadata={"binary_sha256": "binary"}
    )
    compiler = SimpleNamespace(
        target=SimpleNamespace(
            compute_capability=(12, 0), maximum_threads_per_block=1024
        )
    )
    basis = SimpleNamespace(
        natom=1,
        nprimitive=2,
        nao=2,
        representation="cartesian",
        charge=0,
        multiplicity=1,
        atoms=(SimpleNamespace(atomic_number=1),),
        identity="basis-id",
        packed=np.zeros(3),
    )

    with pytest.raises(ValueError, match="one or two density spin blocks"):
        runtime._CudaSources(basis, artifact, compiler, 0, 4, 2, 4096, spin_blocks=3)

    owner = runtime._CudaSources(
        basis, artifact, compiler, 0, 4, 2, 4096, spin_blocks=2
    )
    supported = primitive_abi and (primitive_mode == "coefficients" or normalized_abi)
    assert owner.becke_primitive_supported is supported
    assert owner.resources.becke_primitive is False
    if supported and primitive_mode == "normalized-adjoints":
        assert (
            library.stationary_configure_becke_normalized_adjoint_v1.call_args.args[0]
            == owner.handle
        )
        library.stationary_configure_becke_primitive_v1.assert_not_called()
    elif supported:
        assert library.stationary_configure_becke_primitive_v1.call_args.args[:2] == (
            owner.handle,
            1,
        )
    assert owner.tasks.shape == (2, 9)
    density = np.stack((np.eye(2), 2 * np.eye(2)))
    owner.reset(1.0e-12, density, 3 * density)
    owner.integral(0, "four_center_eri", (0, 1, 0, 1), charge=2.5)

    assert owner.spin_blocks == 2
    assert owner.used == 1
    assert owner.charges[0] == pytest.approx(2.5)
    np.testing.assert_array_equal(owner.tasks[0, :9], [0, 0, 4, -1, 0, 1, 0, 1, 1])

    owner.used = 0
    owner.integral_page(
        0,
        "four_center_eri",
        ((0, 1, 0, 1), (1, 0, 1, 0)),
        charge=2.5,
    )
    assert owner.used == 2
    np.testing.assert_array_equal(
        owner.tasks[:2, :9],
        [
            [0, 0, 4, -1, 0, 1, 0, 1, 1],
            [0, 0, 4, -1, 1, 0, 1, 0, 1],
        ],
    )
    np.testing.assert_allclose(owner.charges[:2], 2.5)
    assert owner.scalar_packed_descriptors == 1
    assert owner.bulk_pack_chunks == 1
    assert owner.bulk_packed_descriptors == 2

    owner.reset(1.0e-12, density, 3 * density)
    owner.page_work_budget = 1
    library.stationary_tasks.reset_mock()
    owner.integral_page(
        0,
        "four_center_eri",
        ((0, 1, 0, 1), (1, 0, 1, 0)),
    )
    owner.flush()
    assert library.stationary_tasks.call_count == 2
    assert owner.primitive_pages == 2
    assert owner.primitive_page_peak_records == 1
    assert owner.bulk_pack_chunks == 2
    assert owner.bulk_packed_descriptors == 2


@pytest.mark.parametrize("aot", (False, True))
@pytest.mark.parametrize("resident_grid", (False, True))
@pytest.mark.parametrize(
    ("cache_bytes", "allocation_delta", "rejected"),
    [(48, 0, False), (0, -48, False), (24, -24, True), (0, -47, True), (48, 1, True)],
)
def test_weight_fusion_orchestration_runs_without_a_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    aot: bool,
    resident_grid: bool,
    cache_bytes: int,
    allocation_delta: int,
    rejected: bool,
    phase_case: str = "disabled",
    native: str = "off",
    force_reduction: str = "separate",
    bad_resident_grid: str | None = None,
) -> None:
    from generativeqc import _stationary_cuda as runtime
    from generativeqc import _stationary_cuda_planning as planning
    from generativeqc import _stationary_cuda_policies as policies
    from generativeqc import _stationary_cuda_prepared as prepared

    monkeypatch.setenv("GENERATIVEQC_DIRECT_FORCE_REDUCTION", force_reduction)
    native_required = native != "off"
    if native_required:
        monkeypatch.setattr(
            runtime, "stationary_cuda_requires_native_integrals", lambda **_: True
        )

    planned_phase_bytes = 1024 if phase_case != "disabled" else 0
    actual_phase_bytes = 1024 if phase_case == "retained" else 0
    if phase_case == "mismatch":
        actual_phase_bytes = 1023
    allocation_delta += actual_phase_bytes - planned_phase_bytes
    original_plan = planning.plan_stationary_cuda_resources

    def phase_plan(**arguments: object) -> object:
        planned = original_plan(**arguments)
        return replace(
            planned,
            phased_becke_bytes=planned_phase_bytes,
            allocation_bytes=planned.allocation_bytes + planned_phase_bytes,
        )

    monkeypatch.setattr(planning, "plan_stationary_cuda_resources", phase_plan)
    contract = SimpleNamespace(
        family="lda", spin="unpolarized", validate=lambda state: state
    )

    class StrictContract(runtime.StationaryDerivativeContract):
        # Inherit the real force-policy selection; replace only state validation.
        def __new__(
            cls, identity: object, *, allow_budget_stationarity: bool = False
        ) -> SimpleNamespace:
            assert allow_budget_stationarity is False
            return contract

    monkeypatch.setattr(runtime, "StationaryDerivativeContract", StrictContract)

    class FakeCompiler:
        def __init__(self) -> None:
            from generative_compiler.common.cuda_target import cuda_target_info

            self.target = cuda_target_info("sm_120")

    real_plan_type = runtime.StationaryGradientPlan
    weight_programs = {
        name: f"{name}-weight-hash"
        for name in ("one_electron", "coulomb", "overlap_pulay")
    }

    class FakePlan:
        source_names = policies._SOURCE_NAMES
        range_exchange_sources = ()
        spin_blocks = 1
        identity = "plan-id"

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def validate_source_coverage(
            self,
            *,
            sources: object = None,
            combined_two_electron: bool = False,
        ) -> object:
            assert combined_two_electron is (
                native == "complete" and force_reduction == "combined"
            )
            return real_plan_type.validate_source_coverage(
                self,
                sources=sources,
                combined_two_electron=combined_two_electron,
            )

        def reduction_program(self, **_kwargs: object) -> object:
            pytest.fail("native complete reduction regenerated TensorIR")

        def integral_block(self, name: str, **_kwargs: object) -> object:
            if aot:
                pytest.fail("packaged endpoint regenerated a weight graph")
            return SimpleNamespace(
                weights=SimpleNamespace(logical_hash=weight_programs[name])
            )

    monkeypatch.setattr(runtime, "CudaCompilerAdapter", FakeCompiler)
    monkeypatch.setattr(runtime, "StationaryGradientPlan", FakePlan)
    monkeypatch.setattr(runtime, "StationaryMeanField", lambda *_a, **_k: object())
    monkeypatch.setattr(runtime, "native_ao_geometry_identity", lambda _basis: "geom")
    monkeypatch.setattr(
        runtime,
        "_layout",
        lambda _basis: (
            np.array([[1.0, 1.0]]),
            np.array([[0, 0, 1, 1, 0, 0, 0, 1.0]], dtype=float),
            ((("", 1.0),),),
            (("nuclear", ()),),
        ),
    )
    monkeypatch.setattr(
        planning,
        "plan_tiles",
        lambda *_a, **options: SimpleNamespace(
            peak_bytes=1024,
            host_bytes=256,
            tile_points=options["tile_points"],
            order=options["order"],
            active_ao_capacity=options["active_ao_capacity"],
            features_only=options["features_only"],
        ),
    )
    tensor_plan = SimpleNamespace(peak_bytes=128, host_bytes=64)
    monkeypatch.setattr(planning, "plan_cuda", lambda *_a, **_k: tensor_plan)

    def artifact(name: str) -> SimpleNamespace:
        metadata = {"binary_sha256": f"{name}-sha", "key": f"{name}-key"}
        if aot and name == "stationary":
            metadata.update(
                artifact_kind="packaged-aot", weight_programs=weight_programs
            )
        return SimpleNamespace(
            library=tmp_path / f"{name}.so",
            metadata=metadata,
        )

    emitted = []

    def emit(requests: object, **options: object) -> tuple[str, dict]:
        emitted.append(requests)
        return "cuda", {}

    def compile_stationary(provider: object, **options: object) -> SimpleNamespace:
        provider()
        return artifact("stationary")

    monkeypatch.setattr(planning, "cached_derivative_cuda_source", emit)
    monkeypatch.setattr(runtime, "compile_stationary_cuda", compile_stationary)
    monkeypatch.setattr(runtime, "compile_grid", lambda *_a, **_k: artifact("grid"))
    monkeypatch.setattr(prepared, "compile_cuda", lambda *_a, **_k: artifact("tensor"))

    if aot:
        for name in ("compile_stationary_cuda", "compile_grid"):
            monkeypatch.setattr(
                runtime, name, lambda *a, **k: pytest.fail("compiler used by AOT")
            )
        monkeypatch.setattr(
            prepared,
            "compile_cuda",
            lambda *a, **k: pytest.fail("compiler used by AOT"),
        )
        monkeypatch.setattr(
            runtime,
            "load_stationary_aot_artifact",
            lambda *a, **k: artifact("stationary"),
        )
        monkeypatch.setattr(
            runtime, "_native_grid_artifact", lambda *a, **k: artifact("grid")
        )

    reduction = MagicMock()
    reduction.__enter__.return_value = reduction
    reduction.execute.return_value = SimpleNamespace(
        outputs={"gradient": np.zeros((2, 3))},
        metrics={"owned_device_bytes": 128, "endpoint_ms": 0.1, "device_ms": 0.05},
    )
    monkeypatch.setattr(prepared, "PreparedCuda", lambda *_a, **_k: reduction)

    owner = MagicMock()
    # These fixtures model the per-tile fallback, not the optional window ABI.
    owner.supports_resident_grid_chunk = False
    owner.supports_resident_indexed_grid_chunk = False
    owner.__enter__.return_value = owner
    owner.phased_becke_supported = phase_case != "old-abi"
    owner.supports_ordered_ao_tasks = False
    owner.borrowed_streams = set()
    owner.finish.return_value = {
        name: np.zeros((2, 3)) for name in policies._SOURCE_NAMES
    }
    owner.reduced.return_value = np.zeros((2, 3))
    admitted: dict[str, int] = {}

    def make_owner(
        _basis: object,
        _artifact: object,
        _compiler: object,
        _device: int,
        _points: int,
        _records: int,
        budget: int,
        *,
        spin_blocks: int = 1,
        target: object = None,
        page_work_budget: int = 2_000_000,
        timeline: object = None,
        profile_device: bool = False,
        source_names: tuple[str, ...] = policies._SOURCE_NAMES,
        integral_derivatives: bool = True,
        fp32_geometry: bool = False,
    ) -> MagicMock:
        assert timeline is not None
        assert profile_device is False
        assert source_names == policies._SOURCE_NAMES
        assert fp32_geometry is False
        admitted["budget"] = budget
        admitted["spin_blocks"] = spin_blocks
        admitted["page_work_budget"] = page_work_budget
        assert integral_derivatives is (not native_required or aot)
        return owner

    monkeypatch.setattr(runtime, "_CudaSources", make_owner)
    owner.metrics.side_effect = lambda: {
        "owned_device_bytes": admitted["budget"] + allocation_delta,
        "center_geometry_bytes": cache_bytes,
        **(
            {"phased_becke_bytes": actual_phase_bytes}
            if phase_case not in ("old-abi", "missing-supported", "disabled")
            else {}
        ),
        "h2d_bytes": 0,
        "d2h_bytes": 0,
        "launches": 1,
        "primitive_records": owner.integral_page.call_count + 1,
        "xc_points": 4,
        "grid_pair_visits": 9,
        "stream": 0,
        "task_descriptors": owner.integral_page.call_count,
        "task_batches": owner.integral_page.call_count,
    }

    grid_owner = MagicMock()
    grid_owner.__enter__.return_value = grid_owner
    grid_owner.metrics.return_value = {"owned_device_bytes": 0}

    def make_grid(*_args: object, **options: object) -> MagicMock:
        # This endpoint requests no AO maps and only borrows force features.
        # Keep the constructor bound to that admitted dense, read-only contract.
        assert options["active_ao_capacity"] is None
        assert options["features_only"] is True
        return grid_owner

    monkeypatch.setattr(runtime, "CudaGrid", make_grid)
    basis = SimpleNamespace(
        identity="basis",
        natom=2,
        nao=1,
        nprimitive=1,
        charge=0,
        atoms=[SimpleNamespace(atomic_number=1)] * 2,
    )
    grid = SimpleNamespace(
        points=np.zeros((4, 3)),
        owners=np.array([0, 0, 1, 1], dtype=np.int64),
        weights=np.ones(4),
    )
    from generativeqc_compiler.method import resolve_method

    method_ir = resolve_method("LDA_XC_PW")
    source = SimpleNamespace(
        method_ir=method_ir,
        functional=method_ir.primitives[0].functional,
        backend="cuda",
        metadata=(3,) + (0,) * 12,
        grid_spec=SimpleNamespace(
            version=1,
            partition_iterations=3,
            coincident_tolerance=1.0e-12,
            radial_points=1,
            angular_polar=1,
            angular_azimuth=2,
            points_per_atom=2,
            point_count=lambda atomic_numbers: 2 * len(tuple(atomic_numbers)),
        ),
        hamiltonian="all-electron",
        ecp_cores=(0, 0),
        atomic_weights=np.ones(4),
        values=np.zeros(1),
        export_work={"reads": 1},
        grid_cache_work={
            "exact_grid_reused": False,
            "retained_bytes": 0,
            "budget_bytes": 0,
            "source_points_checked": 4,
        },
    )
    if resident_grid:
        source.cuda_resident_grid = lambda: SimpleNamespace(
            device=1 if bad_resident_grid == "device" else 0,
            point_count=3 if bad_resident_grid == "point-count" else 4,
            points=1024,
            weights=2048,
            atomic_weights=3072,
        )
    if native_required:
        source.cuda_integral_derivatives = MagicMock(
            return_value=(
                np.zeros((3 if force_reduction == "combined" else 4, 2, 3)),
                {},
            )
            if native == "complete"
            else None
        )
    state = SimpleNamespace(
        identity=SimpleNamespace(
            basis_identity="basis", geometry_identity="geom", method="lda-rks"
        ),
        occupations=np.array([2.0]),
        density=np.ones((1, 1, 1)),
        weighted_density=2 * np.ones((1, 1, 1)),
        grid=grid,
        _source=source,
    )

    def execute() -> object:
        return runtime.complete_rks_cuda_gradient_diagnostic(
            state,
            basis,
            compiler=None if aot else FakeCompiler(),
            target=FakeCompiler().target if aot else None,
            aot_directory=tmp_path if aot else None,
            native_grid_library=tmp_path / "native.so" if aot else None,
            cache=tmp_path / "cache",
            tile_points=4,
            integral_terms=32,
            primitive_tile=16,
        )

    if bad_resident_grid is not None:
        with pytest.raises(ValueError, match="resident molecular-grid lease differs"):
            execute()
        owner.geometry.assert_not_called()
        owner.geometry_molecular_resident_weights.assert_not_called()
        owner.geometry_resident_grid_chunk.assert_not_called()
        return
    if native == "unavailable":
        with pytest.raises(NotImplementedError, match="cannot use AO-task fallback"):
            execute()
        owner.integral_page.assert_not_called()
        owner.reduced.assert_not_called()
        owner.geometry.assert_not_called()
        return
    if rejected:
        message = (
            "stationary phase allocation metrics missing"
            if phase_case == "missing-supported"
            else "allocation disagrees with admitted bytes"
        )
        with pytest.raises(RuntimeError, match=message):
            execute()
        return
    result = execute()
    assert result.work["stationary_weight_programs"] == weight_programs
    assert result.work["primitive_integral_roots_retained"] is (
        not native_required or aot
    )
    if native_required and not aot:
        assert emitted == [(("nuclear", ()),)]
    assert result.work["owned_device_bytes"] == admitted["budget"] + allocation_delta
    assert result.work["center_geometry_bytes"] == cache_bytes
    if resident_grid:
        grid_owner.feature_task.assert_not_called()
        grid_owner.feature_task_device_points.assert_called_once_with(
            1024, 4, None, method_ir.primitives[0].functional.ingredients
        )
        owner.geometry.assert_not_called()
        _, _, _, weight_pointer, _, atomic_pointer, _ = (
            owner.geometry_molecular_resident_weights.call_args.args
        )
        assert (weight_pointer, atomic_pointer) == (2048, 3072)
        assert result.work["grid_owner_source"] == "implicit-atom-major-index"
        assert result.work["grid_owner_h2d_bytes"] == 0
        assert result.work["grid_point_source"] == "exact-native-resident-grid"
        assert result.work["grid_point_h2d_bytes"] == 0
        assert result.work["grid_weight_source"] == "exact-native-resident-grid"
        assert result.work["grid_weight_h2d_bytes"] == 0
        assert result.work["grid_atomic_measure_source"] == "exact-native-resident-grid"
        assert result.work["grid_atomic_measure_h2d_bytes"] == 0
    else:
        grid_owner.feature_task.assert_called_once()
        grid_owner.feature_task_device_points.assert_not_called()
        owner.geometry.assert_called_once()
        owner.geometry_molecular_resident_weights.assert_not_called()
        assert result.work["grid_point_source"] == "host-grid-points"
        assert result.work["grid_point_h2d_bytes"] == 96
        assert result.work["grid_weight_source"] == "host-grid-weights"
        assert result.work["grid_weight_h2d_bytes"] == 32

    owner.nuclear.assert_not_called()
    owner.nuclear_all.assert_called_once()
    (charges,) = owner.nuclear_all.call_args.args
    np.testing.assert_array_equal(charges, [1.0, 1.0])
    assert charges.dtype == np.float64 and charges.flags.c_contiguous

    if native_required:
        owner.reset.assert_not_called()
        owner.reset_geometry.assert_called_once_with(1.0e-12)
        owner.integral_page.assert_not_called()
        owner.reduced.assert_called_once()
        assert result.work["stationary_task_executor"]["sources"] == ()
        if force_reduction == "combined":
            assert "two_electron" in result.components
            assert "coulomb" not in result.components
            assert "exact_exchange" not in result.components
            assert result.work["stationary_native_integral_sources"] == (
                "one_electron",
                "overlap_pulay",
                "two_electron",
            )
        return
    owner.reset.assert_called_once_with(1.0e-12, state.density, state.weighted_density)
    assert admitted["spin_blocks"] == 1
    assert owner.integral_page.call_args_list == [
        call(0, "kinetic", ((0, 0),)),
        call(0, "nuclear_attraction", ((0, 0),), 0, 1),
        call(0, "nuclear_attraction", ((0, 0),), 1, 1),
        call(5, "overlap", ((0, 0),)),
        call(1, "four_center_eri", ((0, 0, 0, 0),)),
    ]
    owner.reduced.assert_called_once_with()
    assert result.work["tensor_executions"] == 0
    assert (
        result.work["stationary_final_reduction"] == "native-seven-source-device-sum-v1"
    )
    assert result.work["stationary_weight_tensor_executions"] == 0
    assert result.work["stationary_weight_roundtrip_bytes"] == 0
    assert result.work["stationary_state_dw_upload_bytes"] == 16
    task_schedule = result.work["stationary_task_executor"]
    assert task_schedule["fixed_capacity"] == 16
    assert task_schedule["resident_capacity"] == 16
    assert task_schedule["page_capacity"] == 16
    assert [source["mode"] for source in task_schedule["sources"]] == [
        "fixed",
        "fixed",
        "fixed",
    ]
    assert [source["producer_pages"] for source in task_schedule["sources"]] == [
        1,
        1,
        1,
    ]
    assert result.execution.endswith("/generated-device-stationary-weights-v1")


@pytest.mark.parametrize("mismatch", ("device", "point-count"))
def test_stationary_grid_rejects_mismatched_resident_lease(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mismatch: str
) -> None:
    test_weight_fusion_orchestration_runs_without_a_device(
        monkeypatch, tmp_path, False, True, 48, 0, False, bad_resident_grid=mismatch
    )


@pytest.mark.parametrize("aot", (False, True))
@pytest.mark.parametrize("resident_grid", (False, True))
@pytest.mark.parametrize(
    "phase_case",
    ("retained", "allocation-fallback", "old-abi", "mismatch", "missing-supported"),
)
def test_optional_phase_allocation_accounting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    aot: bool,
    resident_grid: bool,
    phase_case: str,
) -> None:
    """Admission is conservative; verify actual storage without zero-filling work."""
    test_weight_fusion_orchestration_runs_without_a_device(
        monkeypatch,
        tmp_path,
        aot,
        resident_grid,
        48,
        0,
        phase_case in ("mismatch", "missing-supported"),
        phase_case,
    )


@pytest.mark.parametrize("aot", (False, True))
@pytest.mark.parametrize("native", ("complete", "unavailable"))
def test_required_native_pruning_preserves_nuclear_and_rejects_failed_producer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, aot: bool, native: str
) -> None:
    test_weight_fusion_orchestration_runs_without_a_device(
        monkeypatch, tmp_path, aot, False, 48, 0, False, native=native
    )


@pytest.mark.parametrize("aot", (False, True))
def test_combined_native_source_grouping_in_complete_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, aot: bool
) -> None:
    """A total-force source must retain truthful coverage through final reduction."""
    test_weight_fusion_orchestration_runs_without_a_device(
        monkeypatch,
        tmp_path,
        aot,
        False,
        48,
        0,
        False,
        native="complete",
        force_reduction="combined",
    )


def test_stationary_cuda_production_task_page_default() -> None:
    """Keep the qualified large-page schedule explicit and bounded."""
    import inspect

    from generativeqc._stationary_cuda import (
        _complete_rks_cuda_gradient_diagnostic,
        complete_rks_cuda_gradient_diagnostic,
    )

    for function in (
        _complete_rks_cuda_gradient_diagnostic,
        complete_rks_cuda_gradient_diagnostic,
    ):
        parameter = inspect.signature(function).parameters["primitive_tile"]
        assert parameter.default == 4096


def test_borrowed_grid_owner_outlives_stationary_consumer() -> None:
    """Deferred geometry must drain before its borrowed CUDA stream is destroyed."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    prepared_source = (
        root / "python/generativeqc/_stationary_cuda_prepared.py"
    ).read_text()
    prepared = prepared_source.split("        stack = ExitStack()", 1)[1].split(
        "        self._stack = stack", 1
    )[0]
    assert prepared.index("grid = stack.enter_context(") < prepared.index(
        "sources = stack.enter_context("
    )
    source = (root / "python/generativeqc/_stationary_cuda.py").read_text()
    runtime = source.split("    with ExitStack() as stack:", 1)[1]
    assert runtime.index("ao = stack.enter_context(") < runtime.index(
        "sources = stack.enter_context("
    )
