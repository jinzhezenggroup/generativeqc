"""Host-only checks of the single-variable complete-endpoint experiment."""

import json
import os
import sys
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc_compiler.common.performance import assess_comparison

from benchmarks import pbe0_xc_tile_pairs as benchmark
from tools.generativeqc_validation.record import load_publication_record

BUNDLE = (
    Path(__file__).resolve().parents[2] / "benchmarks/results/pbe0-xc-tiles-20261006"
)


def run_fake_campaign(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: str | None = None,
    *,
    point_batch_tiles: int | None = None,
    point_specialization: bool = False,
    compact: bool = False,
    atoms: int = 48,
    equal_spin: str | None = None,
    work_clock: Any = None,
) -> tuple[dict[str, Any], list[Any]]:
    """Exercise orchestration without a CUDA library, device or reference solve."""
    scientific = {
        "atoms": atoms,
        "geometries_bohr": [[["H", [0.0, 0.0, 0.0]]]] * 2,
    }
    reference = {
        "protocol": scientific,
        "stage": "complete",
        "records": [
            {
                "geometry": geometry,
                "phase": phase,
                "energy": -1.0,
                "forces": [[0.0] * 3],
            }
            for geometry, phase in ((0, "cold"), (1, "moved"))
        ],
    }
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps(reference))
    output = tmp_path / ".artifacts/pairs.json"
    owners = []

    class Owner:
        def __init__(self, tile: int) -> None:
            self.tile = tile
            self.batch_tiles = os.environ["GENERATIVEQC_CUDA_XC_BATCH_TILES"]
            self.point_specialization = os.environ.get(
                "GENERATIVEQC_CUDA_XC_PBE_POINT_SPECIALIZATION"
            )
            self.batch_policies = []
            self.point_policies = []
            self.equal_spin_policy = os.environ.get("GENERATIVEQC_CUDA_XC_EQUAL_SPIN")
            self.equal_spin_policies = []
            self.compact_policy = os.environ["GENERATIVEQC_CUDA_XC_COMPACT_BATCH"]
            self.compact_policies = []
            self._warm_updates = True
            self.closed = False
            self.calls = []

        def set_warm_start_updates(self, enabled: bool) -> None:
            self._warm_updates = enabled

        def _public_dft_cuda_force(
            self, *, tile_points: int | None = None
        ) -> tuple[np.ndarray, dict[str, Any]]:
            requested = {
                "force-request-missing": None,
                "force-request-other": 512,
                "force-request-bool": True,
                "force-request-float": 256.0,
            }.get(mutation, tile_points)
            return np.zeros((1, 3)), {
                "tile_points": 256,
                "grid_tile_points_requested": requested,
                "grid_tile_schedule": (
                    "budget-auto" if mutation == "force-schedule-auto" else "explicit"
                ),
            }

        def execute(self, coords: Any, *, strict: bool, properties: Any) -> Any:
            assert strict is False and properties == ("energy", "forces")
            if work_clock is not None:
                work_clock.work(
                    "cold"
                    if self._warm_updates and coords is None
                    else "moved"
                    if self._warm_updates
                    else "replay"
                )
            self.calls.append((coords, self._warm_updates))
            self.batch_policies.append(os.environ["GENERATIVEQC_CUDA_XC_BATCH_TILES"])
            self.point_policies.append(
                os.environ.get("GENERATIVEQC_CUDA_XC_PBE_POINT_SPECIALIZATION")
            )
            self.equal_spin_policies.append(
                os.environ.get("GENERATIVEQC_CUDA_XC_EQUAL_SPIN")
            )
            self.compact_policies.append(
                os.environ["GENERATIVEQC_CUDA_XC_COMPACT_BATCH"]
            )
            failed_force = (
                mutation == "force-status" and self.tile == 256 and len(self.calls) == 1
            )
            if failed_force:
                forces = None
            elif mutation == "force-route-bypass" and not self._warm_updates:
                forces = np.zeros((1, 3))
            else:
                forces, _ = self._public_dft_cuda_force()
            candidate = (
                self.tile == 512
                or self.point_specialization == "1"
                or self.compact_policy == "1"
            )
            replay = not self._warm_updates
            tile = 256 if candidate and mutation == "tile" else self.tile
            iterations = 2 if candidate and replay and mutation == "iterations" else 1
            fallback = candidate and replay and mutation == "fallback"
            if candidate and mutation == "forces":
                forces[0, 0] = 1e-4
            item = SimpleNamespace(
                energy=-1.0,
                forces=forces,
                status=3 if failed_force else 0,
                status_message="prepared derivative source unavailable"
                if failed_force
                else "",
                converged=True,
                iterations=iterations,
                fock_builds=iterations,
                warm_start_used=True,
                warm_start_fallback=fallback,
                ks_diagnostic=SimpleNamespace(
                    tile_points=tile,
                    to_payload=lambda: {
                        "tile_points": tile,
                        "history": [{}] * iterations,
                    },
                ),
            )
            return SimpleNamespace(items=[item])

        def close(self) -> None:
            self.closed = True

    class Calculator:
        def __init__(self, *, ks_options: Any, **options: Any) -> None:
            assert options["device"] == "cuda"
            if work_clock is not None:
                work_clock.work("constructor")
            self.tile = ks_options.tile_points

        def prepare_batch(self, systems: Any, *, warm_start: bool) -> Owner:
            assert warm_start
            if work_clock is not None:
                work_clock.work("prepare")
            owner = Owner(self.tile)
            owners.append(owner)
            return owner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "host-test")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "scheduler-token")
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(
                Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda: None))
            )
        ),
    )
    monkeypatch.setattr(benchmark, "Calculator", Calculator)
    monkeypatch.setattr(benchmark, "scaling_cases", lambda: {f"water-{atoms}": {}})
    monkeypatch.setattr(
        benchmark, "load_comparison_basis", lambda *args, **kwargs: ({}, None)
    )
    monkeypatch.setattr(benchmark, "protocol", lambda *args, **kwargs: scientific)
    monkeypatch.setattr(benchmark, "source_hashes", dict)
    monkeypatch.setattr(benchmark, "cuda_accelerator_metadata", lambda *args: {})
    monkeypatch.setattr(benchmark, "environment_metadata", lambda **kwargs: {})

    def native_metadata(*args: Any) -> dict[str, bool]:
        if work_clock is not None:
            work_clock.work("provenance")
        return {"same_binary": True}

    monkeypatch.setattr(benchmark, "native_build_metadata", native_metadata)
    if work_clock is not None:
        monkeypatch.setattr(benchmark, "perf_counter", work_clock)
    monkeypatch.setattr(
        benchmark, "require_tuned_native_build", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(benchmark, "normalize_force_work", lambda work: work)
    monkeypatch.setattr(
        benchmark, "read_ao_work", lambda owner: {"tiles": 256 // (owner.tile // 256)}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pbe0_xc_tile_pairs",
            "--atoms",
            str(atoms),
            "--basis-file",
            str(tmp_path / "basis.json"),
            "--reference",
            str(reference_path),
            "--output",
            str(output),
        ],
    )
    if point_batch_tiles is not None:
        sys.argv.extend(["--point-batch-tiles", str(point_batch_tiles)])
    if point_specialization:
        sys.argv.append("--point-specialization")
    if equal_spin is not None:
        sys.argv.extend(["--equal-spin", equal_spin])
    if compact:
        sys.argv.append("--compact-xc-batches")
    try:
        benchmark.main()
    finally:
        assert all(owner.closed for owner in owners)
    return json.loads(output.read_text()), owners


@pytest.mark.parametrize("point_batch_tiles", [None, 32])
@pytest.mark.parametrize("compact", [False, True])
def test_batch_policy_overrides_default_during_owner_rebuilds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    point_batch_tiles: int | None,
    compact: bool,
) -> None:
    """Promotion cannot contaminate baseline, moved owners or the caller's policy."""
    monkeypatch.setenv("GENERATIVEQC_CUDA_XC_BATCH_TILES", "99")
    monkeypatch.setenv("GENERATIVEQC_CUDA_XC_COMPACT_BATCH", "99")
    if compact and point_batch_tiles is None:
        with pytest.raises(SystemExit):
            run_fake_campaign(monkeypatch, tmp_path, compact=True)
        return
    record, owners = run_fake_campaign(
        monkeypatch, tmp_path, point_batch_tiles=point_batch_tiles, compact=compact
    )
    assert record["stage"] == "complete"
    assert os.environ["GENERATIVEQC_CUDA_XC_BATCH_TILES"] == "99"
    assert os.environ["GENERATIVEQC_CUDA_XC_COMPACT_BATCH"] == "99"
    assert record["compact_xc_batch_request"] is compact
    assert {owner.batch_tiles for owner in owners} == (
        {"32"} if compact else ({"1", "32"} if point_batch_tiles else {"1"})
    )
    for index, owner in enumerate(owners):
        assert len(owner.batch_policies) == 14
        assert set(owner.batch_policies) == {owner.batch_tiles}
        expected = "1" if compact and index % 2 == 1 else "0"
        assert owner.compact_policy == expected
        assert set(owner.compact_policies) == {expected}
    assert (
        "python/generativeqc_compiler/dft/xc_tile_batch_cuda.py"
        in record["source_file_sha256"]
    )
    assert "src/dft/cuda_xc_kernels.cuh" in record["source_file_sha256"]


@pytest.mark.parametrize("point_batch_tiles", [None, 32])
@pytest.mark.parametrize("equal_spin", [None, "0", "1"])
def test_point_specialization_preserves_work_and_restores_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    point_batch_tiles: int | None,
    equal_spin: str | None,
) -> None:
    monkeypatch.setenv("GENERATIVEQC_CUDA_XC_BATCH_TILES", "99")
    monkeypatch.setenv("GENERATIVEQC_CUDA_XC_PBE_POINT_SPECIALIZATION", "caller")
    monkeypatch.setenv("GENERATIVEQC_CUDA_XC_EQUAL_SPIN", "caller")
    record, owners = run_fake_campaign(
        monkeypatch,
        tmp_path,
        point_batch_tiles=point_batch_tiles,
        point_specialization=True,
        equal_spin=equal_spin,
    )
    assert record["schema"] == "generativeqc.pbe0-xc-point-family-pairs.v3"
    assert record["point_equal_spin_policy"] == {
        "baseline": equal_spin or "0",
        "candidate": equal_spin or "0",
    }
    assert record["scf_tiles"] == {"baseline": 256, "candidate": 256}
    assert record["point_consumer"] == {
        "baseline": "generic",
        "candidate": "pbe-specialized",
    }
    assert record["point_batch_request"] == (
        {"tiles": point_batch_tiles, "device_bytes": 32 * 1024 * 1024}
        if point_batch_tiles
        else None
    )
    assert os.environ["GENERATIVEQC_CUDA_XC_BATCH_TILES"] == "99"
    assert os.environ["GENERATIVEQC_CUDA_XC_PBE_POINT_SPECIALIZATION"] == "caller"
    assert os.environ["GENERATIVEQC_CUDA_XC_EQUAL_SPIN"] == "caller"
    assert [owner.point_specialization for owner in owners] == ["0", "1"]
    assert {owner.tile for owner in owners} == {256}
    for owner in owners:
        assert owner.batch_tiles == str(point_batch_tiles or 1)
        assert set(owner.batch_policies) == {owner.batch_tiles}
        assert set(owner.point_policies) == {owner.point_specialization}
        assert set(owner.equal_spin_policies) == {equal_spin or "0"}
        assert owner.equal_spin_policy == (equal_spin or "0")
    for group in ("setup", "priming", "samples"):
        assert all(
            row["diagnostics"]["requested_equal_spin_policy"] == (equal_spin or "0")
            for row in record[group]
        )


def test_tiles_force_policy_and_frozen_replays(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cold/prime work stays outside timing; both replay arms retain full SCF."""
    record, owners = run_fake_campaign(monkeypatch, tmp_path)
    assert record["stage"] == "complete"
    assert record["scf_tiles"] == {"baseline": 256, "candidate": 512}
    assert record["force_tile_points"] == 256
    assert len(record["setup"]) == len(record["priming"]) == 4
    assert len(record["samples"]) == 20
    assert {owner.tile for owner in owners} == {256, 512}
    for owner in owners:
        assert any(updates for _, updates in owner.calls)
        assert any(not updates for _, updates in owner.calls)
    for phase in ("warm", "moved-warm"):
        samples = [row for row in record["samples"] if row["phase"] == phase]
        assert record["assessments"][phase] == assess_comparison(samples)
        for row in samples:
            diagnostic = row["diagnostics"]
            tile = record["scf_tiles"][row["selection"]]
            assert diagnostic["native_ks_diagnostic"]["tile_points"] == tile
            assert diagnostic["native_force_work_raw"]["tile_points"] == 256
            assert (
                diagnostic["native_force_work_raw"]["grid_tile_points_requested"] == 256
            )
            assert (
                diagnostic["native_force_work_raw"]["grid_tile_schedule"] == "explicit"
            )
            assert diagnostic["native_scf_ao_work"]["tiles"] == 256 // (tile // 256)
            assert diagnostic["iterations"] == diagnostic["fock_builds"] == 1


def test_compact_campaign_covers_small_ao_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Small mapped domains use complete E+F, not an isolated XC timing gate."""
    record, owners = run_fake_campaign(
        monkeypatch, tmp_path, atoms=12, point_batch_tiles=32, compact=True
    )
    assert record["protocol"]["atoms"] == 12
    assert record["scf_tiles"] == {"baseline": 256, "candidate": 256}
    assert len(record["samples"]) == 20
    assert {owner.batch_tiles for owner in owners} == {"32"}
    assert {owner.compact_policy for owner in owners} == {"0", "1"}


@pytest.mark.parametrize("mutation", ["tile", "iterations", "fallback", "forces"])
def test_invalid_controls_work_and_vectors_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str
) -> None:
    """A faster-looking invalid replay cannot become accepted timing evidence."""
    with pytest.raises(AssertionError):
        run_fake_campaign(monkeypatch, tmp_path, mutation)


def test_failed_force_reports_public_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(
        RuntimeError,
        match="baseline E\\+F failed: status=3, message=prepared derivative source unavailable",
    ):
        run_fake_campaign(monkeypatch, tmp_path, "force-status")


@pytest.mark.parametrize(
    "mutation",
    (
        "force-request-missing",
        "force-request-other",
        "force-request-bool",
        "force-request-float",
        "force-schedule-auto",
    ),
)
def test_actual_fixed_force_request_is_required(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str
) -> None:
    with pytest.raises(RuntimeError, match="fixed force tile request was not honored"):
        run_fake_campaign(monkeypatch, tmp_path, mutation, point_specialization=True)


def test_native_force_route_cannot_reuse_a_previous_force_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="force request receipt unavailable"):
        run_fake_campaign(
            monkeypatch, tmp_path, "force-route-bypass", point_specialization=True
        )


def synthetic_point_family_evidence(candidate_seconds: float) -> tuple[dict, dict]:
    """Use retained baseline vectors as fixtures, not measured specialization data."""
    record = deepcopy(
        load_publication_record(BUNDLE, role="samples", name="pairs-96.json")
    )
    reference = load_publication_record(BUNDLE, role="input", name="reference-96.json")
    record.update(
        schema="generativeqc.pbe0-xc-point-family-pairs.v1",
        point_specialization=True,
        point_consumer={"baseline": "generic", "candidate": "pbe-specialized"},
        scf_tiles={"baseline": 256, "candidate": 256},
        point_batch_request=None,
    )
    for group in ("setup", "priming", "samples"):
        for row in record[group]:
            geometry = row.get("geometry", int(row.get("phase") == "moved-warm"))
            baseline = next(
                item
                for item in record[group]
                if item["selection"] == "baseline"
                and item.get("geometry", int(item.get("phase") == "moved-warm"))
                == geometry
            )
            row["diagnostics"] = deepcopy(baseline["diagnostics"])
            row["seconds"] = (
                10.0 if row["selection"] == "baseline" else candidate_seconds
            )
    for phase in ("warm", "moved-warm"):
        record["assessments"][phase] = assess_comparison(
            [row for row in record["samples"] if row["phase"] == phase]
        )
    return record, reference


def explicit_equal_spin_evidence(
    policy: str, seconds: float = 9.0
) -> tuple[dict, dict]:
    record, reference = synthetic_point_family_evidence(seconds)
    record.update(
        schema="generativeqc.pbe0-xc-point-family-pairs.v3",
        point_equal_spin_policy={"baseline": policy, "candidate": policy},
        point_spin_channels=1,
        point_family_effect=(
            "ordinary-physical-family-binding"
            if policy == "0"
            else "shared-method-bound-equal-spin-physical"
        ),
    )
    for group in ("setup", "priming", "samples"):
        for row in record[group]:
            row["diagnostics"]["requested_equal_spin_policy"] = policy
    record["lifecycle_timing"] = {
        "version": 1,
        "scope": "synthetic lifecycle fixture for consumer tests only",
        "continuous_cold_wallclock": False,
    }
    epoch = 100.0
    prepared = {}
    for row in record["preparation"]:
        row["calculator_interval"] = [epoch, epoch + 1.0]
        row["calculator_seconds"] = 1.0
        epoch += 2.0
        row["preparation_interval"] = [epoch, epoch + row["seconds"]]
        epoch = row["preparation_interval"][1]
        # Derive the field from its retained timestamps after float rounding.
        row["seconds"] = row["preparation_interval"][1] - row["preparation_interval"][0]
        prepared[row["selection"]] = row
    for row in record["setup"]:
        row["execution_interval"] = [epoch, epoch + row["seconds"]]
        epoch = row["execution_interval"][1] + 1.0
        row["seconds"] = row["execution_interval"][1] - row["execution_interval"][0]
        intervals = (
            [
                prepared[row["selection"]]["calculator_interval"],
                prepared[row["selection"]]["preparation_interval"],
                row["execution_interval"],
            ]
            if row["geometry"] == 0
            else [row["execution_interval"]]
        )
        row["lifecycle"] = {
            "segments": deepcopy(intervals),
            "own_work_seconds": sum(b - a for a, b in intervals),
            "observed_span_seconds": intervals[-1][1] - intervals[0][0],
            "excluded_gap_seconds": sum(b[0] - a[1] for a, b in pairwise(intervals)),
            "continuous": row["geometry"] == 1,
        }
    return record, reference


@pytest.mark.parametrize("constructor_seconds", [11.0, 23.5])
def test_constructor_prepare_first_and_move_costs_are_measured_separately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, constructor_seconds: float
) -> None:
    """Delay actual fake work, independently of how often the clock is read."""

    class WorkClock:
        value = 100.0

        def __call__(self) -> float:
            return self.value

        def work(self, kind: str) -> None:
            self.value += {
                "constructor": constructor_seconds,
                "prepare": 7.0,
                "provenance": 2.0,
                "cold": 17.0,
                "moved": 19.0,
                "replay": 3.0,
            }[kind]

    record, _ = run_fake_campaign(
        monkeypatch, tmp_path, point_specialization=True, work_clock=WorkClock()
    )
    assert record["lifecycle_timing"]["continuous_cold_wallclock"] is False
    for row in record["preparation"]:
        assert row["calculator_seconds"] == constructor_seconds
        assert row["seconds"] == 7.0
    for row in record["setup"]:
        life = row["lifecycle"]
        if row["geometry"] == 0:
            assert row["seconds"] == 17.0
            assert life["own_work_seconds"] == constructor_seconds + 24.0
            gap = constructor_seconds + 11.0 if row["selection"] == "baseline" else 22.0
            assert life["excluded_gap_seconds"] == gap
            assert life["observed_span_seconds"] == life["own_work_seconds"] + gap
            assert life["continuous"] is False
        else:
            assert row["seconds"] == life["own_work_seconds"] == 19.0
            assert life["excluded_gap_seconds"] == 0.0
            assert life["continuous"] is True
