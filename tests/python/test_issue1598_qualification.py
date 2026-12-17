"""Host regressions for the historical #1598 qualification runner/reducer."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import _native

from tools import reduce_issue1598_incremental_qualification as reducer

ROOT = Path(__file__).resolve().parents[2]
CAPSULE = ROOT / "benchmarks/results/issue1598-incremental-direct-jk-20261011"


def test_private_allocation_is_required_and_unambiguous(tmp_path: Path) -> None:
    path = tmp_path / "sample.json"
    record = {"allocation_proof": "private"}
    with pytest.raises(ValueError, match="identity"):
        reducer._ks_allocation(record, path)
    proof = path.with_suffix(".allocation.json")
    proof.write_text('{"private_allocation": {}}')
    with pytest.raises(ValueError, match="identity"):
        reducer._ks_allocation(record, path)
    allocation = {"hostname": "synthetic-worker"}
    proof.write_text(json.dumps({"private_allocation": allocation}))
    assert reducer._ks_allocation(record, path) == allocation
    with pytest.raises(ValueError, match="ambiguous"):
        reducer._ks_allocation({**record, "allocation": allocation}, path)
    assert reducer._ks_allocation({"allocation": allocation}, path) == allocation


def _ks_identity(atoms: int, mode: str = "off") -> dict:
    raw = (ROOT / (f"benchmarks/inputs/ks-reference-{atoms}.json.gz")).read_bytes()
    return {
        "protocol": json.loads(gzip.decompress(raw))["protocol"],
        "reference_sha256": hashlib.sha256(raw).hexdigest(),
        "native_build": {
            "library_sha256": "a" * 64,
            "probe": {"source_identity": "b" * 64, "device": {"name": "gpu"}},
        },
        "allocation": {"hostname": "host"},
        "environment": {
            "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK": "1" if mode == "on" else "0",
            "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL": "8",
            "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_DENSITY_RMS_THRESHOLD": "0",
        },
        "harness_sha256": hashlib.sha256(
            (ROOT / "benchmarks/issue1598_ks_cold_control.py").read_bytes()
        ).hexdigest(),
    }


def _ks_numerics(atoms: int) -> dict:
    reference = json.loads(
        gzip.decompress(
            (ROOT / (f"benchmarks/inputs/ks-reference-{atoms}.json.gz")).read_bytes()
        )
    )
    oracle = next(row for row in reference["records"] if row["phase"] == "cold")
    return {
        "energy": oracle["energy"],
        "forces": oracle["forces"],
        "converged": True,
        "native_status": 0,
    }


def _record(round: int) -> dict:
    record = {
        "benchmark": "compare_gpu4pyscf_batch",
        "workload": {"case": "water-12", "ao_count": 96, "batch_size": 1},
        "gate": {"passed": True},
        "native_build": {
            "library_sha256": "a" * 64,
            "probe": {"source_identity": "b" * 64},
        },
        "environment": {
            "git": {"commit": "c" * 40, "dirty": False},
            "host": {"node": "host"},
            "accelerator": {
                "name": "gpu",
                "device_id": 0,
                "driver_version": 1,
                "runtime_version": 1,
            },
        },
        "settings": {
            "gates": {
                "maximum_energy_error_hartree": 1e-8,
                "maximum_force_error_hartree_per_bohr": 1e-7,
            }
        },
        "generativeqc": {
            "cold_seconds": 1.0,
            "warm_median_seconds": 0.1,
            "energies_hartree": [float(round)],
            "forces_hartree_per_bohr": [[[0.0, 0.0, 0.0]]],
            "warm_samples": [
                {
                    "convergence": [
                        {
                            "iterations": 1,
                            "incremental_direct_jk": {
                                "active": True,
                                "anchor_full_builds": 1,
                                "bypass_full_builds": 0,
                                "post_scf_full_builds": 2,
                                "delta_builds": 0,
                                "full_candidate_shell_quartets": 0,
                                "full_rejected_shell_quartets": 0,
                                "delta_candidate_shell_quartets": 0,
                                "delta_rejected_shell_quartets": 0,
                                "full_admitted_shell_quartets": 0,
                                "delta_admitted_shell_quartets": 0,
                                "full_admitted_quartet_tiles": 0,
                                "delta_admitted_quartet_tiles": 0,
                                "quartet_work_counters_valid": False,
                            },
                        }
                    ]
                }
            ],
        },
    }

    sample = record["generativeqc"]["warm_samples"][0]
    sample["convergence"][0]["converged"] = True
    sample["seconds"] = 0.1
    record["generativeqc"]["warm_seconds"] = [0.1] * 3
    for key in ("energies_hartree", "forces_hartree_per_bohr"):
        sample[key] = copy.deepcopy(record["generativeqc"][key])
    record["generativeqc"]["warm_samples"] = [copy.deepcopy(sample) for _ in range(3)]
    record["generativeqc"]["cold_convergence"] = copy.deepcopy(sample["convergence"])
    record["gpu4pyscf"] = copy.deepcopy(record["generativeqc"])
    return record


def _point(root: Path, mode: str, round: int, record: dict | None) -> None:
    path = root / "rhf" / f"direct-12-{mode}-{round}.json"
    path.parent.mkdir(exist_ok=True)
    path.with_suffix(".outcome").write_text(
        json.dumps(
            {
                "exit_code": 0 if record is not None else 42,
                "attempt": 1 if record is not None else 2,
            }
        )
    )
    if record is not None:
        record = copy.deepcopy(record)
        for convergence in [
            record["generativeqc"]["cold_convergence"],
            *[
                sample["convergence"]
                for sample in record["generativeqc"]["warm_samples"]
            ],
        ]:
            convergence[0]["incremental_direct_jk"].update(
                active=mode == "incremental", requested=mode == "incremental"
            )
        path.write_text(json.dumps(record))


@pytest.fixture
def matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(reducer, "POPULATIONS", ("rhf",))
    monkeypatch.setattr(reducer, "SIZES", ((12, 96),))
    for mode in ("baseline", "incremental"):
        for round in (1, 2):
            _point(tmp_path, mode, round, _record(round))
    return tmp_path


def _rows(root: Path) -> tuple:
    return reducer._hf_rows(
        argparse.Namespace(
            maximum_energy_difference=1e-8,
            maximum_force_difference=1e-7,
        ),
        root,
    )


def test_runner_outcomes_and_all_rounds_are_reduced(matrix: Path) -> None:
    rows, sha, failures = _rows(matrix)
    assert sha == "a" * 64
    assert not failures
    assert [row["round"] for row in rows] == [1, 2, "all-matched"]
    assert rows[0]["incremental_warm_work"]["sample_count"] == 3


def test_partial_success_pairs_by_round_without_shifting(matrix: Path) -> None:
    _point(matrix, "incremental", 1, None)
    rows, _, failures = _rows(matrix)
    assert rows[0]["round"] == 2
    assert rows[0]["maximum_energy_difference_hartree"] == 0
    assert len(failures) == 1


def test_disjoint_successes_are_not_paired(matrix: Path) -> None:
    _point(matrix, "incremental", 1, None)
    _point(matrix, "baseline", 2, None)
    rows, _, failures = _rows(matrix)
    assert not rows
    assert len(failures[0]["failed_points"]) == 2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, True])
def test_unpaired_success_still_validates_timing(matrix: Path, value: object) -> None:
    _point(matrix, "incremental", 1, None)
    _point(matrix, "incremental", 2, None)
    record = _record(1)
    record["generativeqc"]["cold_seconds"] = value
    _point(matrix, "baseline", 1, record)
    with pytest.raises(ValueError):
        _rows(matrix)


@pytest.mark.parametrize("field,value", [("passed", "true"), ("passed", False)])
def test_unpaired_success_cannot_skip_reference_gate(
    matrix: Path, field: str, value: object
) -> None:
    _point(matrix, "incremental", 1, None)
    _point(matrix, "incremental", 2, None)
    record = _record(1)
    record["gate"][field] = value
    _point(matrix, "baseline", 1, record)
    with pytest.raises(ValueError, match="independent reference"):
        _rows(matrix)


def test_round_two_numerical_failure_is_retained(matrix: Path) -> None:
    record = _record(2)
    for engine in ("generativeqc", "gpu4pyscf"):
        for sample in (record[engine], *record[engine]["warm_samples"]):
            sample["energies_hartree"][0] += 1
    _point(matrix, "incremental", 2, record)
    rows, _, _ = _rows(matrix)
    assert not next(row for row in rows if row["round"] == 2)["numerical_gate_passed"]


@pytest.mark.parametrize("value", [True, -1, 1.5, "1"])
def test_invalid_work_counts_fail(value: object) -> None:
    record = _record(1)
    record["generativeqc"]["warm_samples"][0]["convergence"][0][
        "incremental_direct_jk"
    ]["delta_builds"] = value
    with pytest.raises(ValueError, match="nonnegative integers"):
        reducer._incremental_work(record)


def test_all_failed_matrix_writes_negative_summary(
    matrix: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mode in ("baseline", "incremental"):
        for round in (1, 2):
            _point(matrix, mode, round, None)
    monkeypatch.setattr(reducer, "KS_SAMPLES", ())
    output = matrix / "summary.json"
    monkeypatch.setattr(
        sys, "argv", ["reduce", "--input", str(matrix), "--output", str(output)]
    )
    reducer.main()
    result = json.loads(output.read_text())
    assert result["any_point_failed"]
    assert result["all_numerical_gates_passed"] is False
    assert result["best_warm_speedup"] is None


@pytest.mark.parametrize(
    "function,call,prefix",
    [
        (
            "run_point",
            "run_point rhf incremental water-12 12 1",
            "rhf/direct-12-incremental-1",
        ),
        ("ks_point", "ks_point on 48 1", "ks/pbe0-48-on-1"),
    ],
)
def test_failed_runner_keeps_real_exit_code(
    tmp_path: Path, function: str, call: str, prefix: str
) -> None:
    source = (
        ROOT / "benchmarks/run_issue1598_incremental_qualification.sh"
    ).read_text()
    start = source.index(f"{function}() {{")
    end = source.index("\n}\n", start) + 3
    (tmp_path / "ks").mkdir()
    script = f"""set -eu
output={tmp_path.as_posix()!r}
point_timeout=1
rebuild_interval=8
python=unused
ledger() {{ :; }}
sleep() {{ :; }}
timeout() {{ return 42; }}
{source[start:end]}
{call}
"""
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    )
    assert "exit=42" in result.stderr
    for attempt in (1, 2):
        assert json.loads(
            (tmp_path / f"{prefix}-attempt{attempt}.outcome").read_text()
        ) == {
            "exit_code": 42,
            "attempt": attempt,
        }
    assert json.loads((tmp_path / f"{prefix}.outcome").read_text()) == {
        "exit_code": 42,
        "attempt": 2,
        "retried": True,
    }


@pytest.mark.parametrize("success", [1, 2, None])
def test_ks_runner_promotes_matching_private_proof(
    tmp_path: Path, success: int | None
) -> None:
    source = (
        ROOT / "benchmarks/run_issue1598_incremental_qualification.sh"
    ).read_text()
    start = source.index("ks_point() {")
    end = source.index("\n}\n", start) + 3
    (tmp_path / "ks").mkdir()
    script = f"""set -eu
output={tmp_path.as_posix()!r}
point_timeout=1
python=unused
ledger() {{ :; }}
sleep() {{ :; }}
timeout() {{
  echo '{{"allocation_proof":"private"}}' > "$attempt_prefix.json"
  if [[ "{success}" != None ]]; then
    (umask 077; printf '{{"private_allocation":{{"sample":%s}}}}' "$attempt" \
      > "$attempt_prefix.allocation.json")
    [[ "$attempt" == "{success}" ]] || return 42
  fi
  return 0
}}
{source[start:end]}
ks_point on 48 1
"""
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )
    path = tmp_path / "ks" / "pbe0-48-on-1.json"
    outcome = path.with_suffix(".outcome")
    if success is None:
        assert result.returncode != 0
        assert not outcome.exists()
        return
    assert result.returncode == 0, result.stderr
    assert json.loads(outcome.read_bytes()) == {"exit_code": 0, "attempt": success}
    assert path.with_suffix(".allocation.json").stat().st_mode & 0o077 == 0
    record = json.loads(path.read_bytes())
    assert reducer._ks_allocation(record, path) == {"sample": success}


@pytest.fixture
def ks_control(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Load the complete runner with only GPU/native work replaced by doubles."""
    cupy = SimpleNamespace(
        cuda=SimpleNamespace(
            Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda: None))
        )
    )
    # Use an uncached module so the temporary CuPy replacement cannot leak into
    # a later canonical import of the benchmark in the same pytest process.
    spec = importlib.util.spec_from_file_location(
        "issue1598_ks_control_probe", ROOT / "benchmarks/issue1598_ks_cold_control.py"
    )
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "cupy", cupy)
        spec.loader.exec_module(runner)
    monkeypatch.chdir(ROOT)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("host control-flow test attempted native-library loading")

    monkeypatch.setattr(_native, "load_library", forbidden)
    item = SimpleNamespace(
        energy=-1.0,
        forces=np.zeros((2, 3)),
        converged=True,
        status=0,
        status_message="success",
        iterations=2,
        fock_builds=2,
        density_rms=0.0,
        physical_residual_rms=0.0,
        warm_start_used=False,
        warm_start_fallback=False,
        incremental_direct_jk=None,
        ks_diagnostic=None,
    )
    state = SimpleNamespace(
        runner=runner,
        item=item,
        acceptance={"gate": True},
        execute_error=None,
        oracle=None,
        output=tmp_path / "control.json",
    )

    class Owner:
        closed = False

        def _public_dft_cuda_force(self, *args: object) -> tuple:
            return np.zeros((2, 3)), {}

        def execute(self, *, strict: bool, properties: tuple[str, ...]) -> object:
            assert strict is False and properties == ("energy", "forces")
            if state.execute_error is not None:
                raise state.execute_error
            return SimpleNamespace(items=(item,))

        def close(self) -> None:
            self.closed = True

    state.owner = Owner()
    monkeypatch.setattr(
        runner,
        "scaling_cases",
        lambda: {f"water-{atoms}": SimpleNamespace(atoms=()) for atoms in (48, 96)},
    )
    monkeypatch.setattr(
        runner, "load_comparison_basis", lambda *args, **kwargs: (object(), {})
    )
    monkeypatch.setattr(
        runner,
        "protocol",
        lambda atoms, *args, **kwargs: _ks_identity(atoms)["protocol"],
    )
    monkeypatch.setattr(
        runner,
        "Calculator",
        lambda **kwargs: SimpleNamespace(
            prepare_batch=lambda *args, **kwargs: state.owner
        ),
    )
    monkeypatch.setattr(runner, "native_build_metadata", lambda calculator: {})
    monkeypatch.setattr(
        runner, "require_tuned_native_build", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(runner, "read_ao_work", lambda owner: {})

    def acceptance(result: object, oracle: dict) -> dict:
        state.oracle = oracle
        return state.acceptance

    monkeypatch.setattr(runner, "check_endpoint", acceptance)
    monkeypatch.setattr(sys, "argv", ["ks-control", str(state.output), "96"])
    return state


@pytest.mark.parametrize("atoms", [48, 96])
def test_ks_oracle_selection_matches_both_supported_sizes(
    ks_control: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, atoms: int
) -> None:
    monkeypatch.setattr(sys, "argv", ["ks-control", str(ks_control.output), str(atoms)])
    ks_control.runner.main()
    record = json.loads(ks_control.output.read_text())
    expected = _ks_identity(atoms)
    assert record["reference_sha256"] == expected["reference_sha256"]
    assert record["protocol"] == expected["protocol"]
    oracle = _ks_numerics(atoms)
    assert ks_control.oracle["energy"] == oracle["energy"]
    assert ks_control.oracle["forces"] == oracle["forces"]
    assert record["status"] == "measured"
    assert ks_control.owner.closed


@pytest.mark.parametrize(
    "policy",
    ["GENERATIVEQC_CUDA_KS_DEVICE_FINAL_VALIDATION", "GENERATIVEQC_CUDA_XC_EQUAL_SPIN"],
)
def test_ks_sample_preserves_only_scientific_switches(
    ks_control: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    monkeypatch.setenv(policy, "0")
    monkeypatch.setenv("GENERATIVEQC_PRIVATE_FIXTURE", "excluded")
    ks_control.runner.main()
    environment = json.loads(ks_control.output.read_bytes())["environment"]
    assert environment[policy] == "0"
    assert "GENERATIVEQC_PRIVATE_FIXTURE" not in environment


@pytest.mark.parametrize("mutation", ["source", "device", "oracle", "nan", "gate"])
def test_measured_identity_and_reference_values_fail_closed(
    matrix: Path, mutation: str
) -> None:
    record = _record(2)
    if mutation == "source":
        record["environment"]["git"]["commit"] = "d" * 40
    elif mutation == "device":
        record["environment"]["accelerator"]["name"] = "another GPU"
    elif mutation == "gate":
        record["settings"]["gates"]["maximum_energy_error_hartree"] = 1.0
    else:
        record["gpu4pyscf"]["warm_samples"][2]["forces_hartree_per_bohr"][0][0][1] = (
            float("nan") if mutation == "nan" else 1.0
        )
    _point(matrix, "incremental", 2, record)
    with pytest.raises(ValueError):
        _rows(matrix)


@pytest.mark.parametrize("accepted", [True, False, "true", None])
def test_ks_reducer_consumes_check_endpoint_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: object
) -> None:
    monkeypatch.setattr(reducer, "KS_SAMPLES", (("off", 48, 1),))
    root = tmp_path / "ks"
    root.mkdir()
    (root / "pbe0-48-off-1.outcome").write_text('{"exit_code":0,"attempt":1}')
    (root / "pbe0-48-off-1.json").write_text(
        json.dumps(
            {
                "schema": "issue1598.ks-cold-control.v1",
                "status": "measured",
                **_ks_identity(48),
                **_ks_numerics(48),
                "complete_seconds": 1.0,
                "iterations": 2,
                "fock_builds": 2,
                "incremental_direct_jk": {"active": False},
                "acceptance": {
                    "energy_error": 0.0,
                    "force_error": 0.0,
                    "gate": accepted,
                },
            }
        )
    )
    if accepted is True:
        rows, failures = reducer._ks_rows(tmp_path)
        assert len(rows) == 2 and not failures
    else:
        with pytest.raises(ValueError, match="independent acceptance failed"):
            reducer._ks_rows(tmp_path)


@pytest.mark.parametrize("gate", [True, False, "true", None, 1])
def test_ks_runner_consumes_real_gate_key(
    ks_control: SimpleNamespace, gate: object
) -> None:
    ks_control.acceptance = {"gate": gate}
    if gate is True:
        ks_control.runner.main()
    else:
        with pytest.raises(SystemExit) as caught:
            ks_control.runner.main()
        assert caught.value.code == 3
    record = json.loads(ks_control.output.read_text())
    assert record["acceptance"] == {"gate": gate}
    assert record["status"] == ("measured" if gate is True else "failed")
    assert record["energy"] == ks_control.item.energy
    assert record["forces"] == ks_control.item.forces.tolist()
    assert ks_control.owner.closed


def test_ks_runner_execution_failure_retains_record_and_closes_owner(
    ks_control: SimpleNamespace,
) -> None:
    failure = RuntimeError("injected endpoint failure")
    ks_control.execute_error = failure
    with pytest.raises(RuntimeError) as caught:
        ks_control.runner.main()
    assert caught.value is failure
    record = json.loads(ks_control.output.read_text())
    assert record["status"] == "failed"
    assert record["stage"] == "execute"
    assert record["error"] == "RuntimeError"
    assert "injected endpoint failure" not in json.dumps(record)
    assert record["reference_sha256"] == _ks_identity(96)["reference_sha256"]
    assert ks_control.owner.closed


def test_ks_runner_mismatched_protocol_rejects_before_native_work(
    ks_control: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ks_control.runner, "protocol", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        ks_control.runner,
        "Calculator",
        lambda **kwargs: pytest.fail("mismatched oracle reached native work"),
    )
    with pytest.raises(ValueError, match="reference does not match"):
        ks_control.runner.main()
    assert not ks_control.output.exists()


@pytest.mark.parametrize("mutation", ["median", "seconds", "missing_success"])
def test_timing_summary_and_success_inventory_are_strict(
    matrix: Path, mutation: str
) -> None:
    record = _record(2)
    if mutation == "median":
        record["generativeqc"]["warm_median_seconds"] = 0.01
    elif mutation == "seconds":
        record["generativeqc"]["warm_samples"][0]["seconds"] = -1
    _point(matrix, "incremental", 2, record)
    if mutation == "missing_success":
        (matrix / "rhf/direct-12-incremental-2.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        _rows(matrix)


def test_paired_gate_checks_nonfinal_samples(matrix: Path) -> None:
    record = _record(2)
    for engine in ("generativeqc", "gpu4pyscf"):
        record[engine]["warm_samples"][0]["energies_hartree"][0] += 1
    _point(matrix, "incremental", 2, record)
    rows, _, _ = _rows(matrix)
    assert (
        next(row for row in rows if row["round"] == 2)[
            "maximum_energy_difference_hartree"
        ]
        == 1.0
    )
    assert not next(row for row in rows if row["round"] == 2)["numerical_gate_passed"]


def test_missing_cold_arrays_are_explicitly_unqualified(matrix: Path) -> None:
    rows, _, _ = _rows(matrix)
    assert rows[0]["warm_numerical_gate_passed"] is True
    assert rows[0]["cold_numerical_gate_passed"] is False
    assert rows[0]["numerical_gate_passed"] is False
    assert rows[-1]["cold_speedup_qualified"] is False
    assert rows[-1]["numerical_gate_passed"] is False


def test_cold_work_is_separate_from_no_opportunity_warm_work(matrix: Path) -> None:
    record = _record(1)
    diagnostics = record["generativeqc"]["cold_convergence"][0]["incremental_direct_jk"]
    diagnostics.update(anchor_full_builds=19, delta_builds=19)
    _point(matrix, "incremental", 1, record)
    rows, _, _ = _rows(matrix)
    row = rows[0]
    assert row["incremental_warm_work"]["no_incremental_opportunity"] is True
    assert row["incremental_cold_work"]["no_incremental_opportunity"] is False
    assert row["incremental_cold_work"]["delta_builds"] == 19
    assert row["incremental_cold_work"]["quartet_work_counters_valid"] is False
    assert (
        row["incremental_cold_work"]["admitted_quartet_tile_reduction_fraction"] is None
    )


@pytest.mark.parametrize("damage", [None, "energy", "force", "nan", "partial"])
def test_actual_cold_arrays_need_independent_gates(damage: str | None) -> None:
    record = _record(1)
    for engine in ("generativeqc", "gpu4pyscf"):
        for key in ("energies_hartree", "forces_hartree_per_bohr"):
            record[engine]["cold_" + key] = copy.deepcopy(record[engine][key])
    if damage == "energy":
        record["generativeqc"]["cold_energies_hartree"][0] += 1
    elif damage in ("force", "nan"):
        record["generativeqc"]["cold_forces_hartree_per_bohr"][0][0][1] = (
            float("nan") if damage == "nan" else 1
        )
    elif damage == "partial":
        del record["generativeqc"]["cold_energies_hartree"]
    if damage is None:
        assert reducer._cold_gate(record) is True
    else:
        with pytest.raises(ValueError):
            reducer._cold_gate(record)


@pytest.mark.parametrize(
    "mode,active", [("on", False), ("off", True), ("on", "true"), ("off", None)]
)
def test_ks_wrong_route_cannot_enter_timing_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, active: object
) -> None:
    monkeypatch.setattr(reducer, "KS_SAMPLES", ((mode, 48, 1),))
    root = tmp_path / "ks"
    root.mkdir()
    (root / f"pbe0-48-{mode}-1.outcome").write_text('{"exit_code":0,"attempt":1}')
    (root / f"pbe0-48-{mode}-1.json").write_text(
        json.dumps(
            {
                "schema": "issue1598.ks-cold-control.v1",
                "status": "measured",
                "incremental_direct_jk": {"active": active},
                "acceptance": {"gate": True},
                "complete_seconds": 1.0,
            }
        )
    )
    with pytest.raises(ValueError, match="route"):
        reducer._ks_rows(tmp_path)


@pytest.mark.parametrize("mode", ["baseline", "incremental"])
def test_hf_wrong_route_fails_closed(matrix: Path, mode: str) -> None:
    path = matrix / f"rhf/direct-12-{mode}-1.json"
    record = json.loads(path.read_text())
    record["generativeqc"]["cold_convergence"][0]["incremental_direct_jk"]["active"] = (
        mode == "baseline"
    )
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="HF route"):
        _rows(matrix)


@pytest.mark.parametrize("engine", ["generativeqc", "gpu4pyscf"])
def test_failed_cold_endpoint_is_not_a_timing_sample(matrix: Path, engine: str) -> None:
    record = _record(1)
    record[engine]["cold_convergence"][0]["converged"] = False
    _point(matrix, "incremental", 1, record)
    with pytest.raises(ValueError, match="cold endpoint did not converge"):
        _rows(matrix)


@pytest.mark.parametrize(
    "option,value",
    [
        ("--maximum-energy-difference", "1"),
        ("--maximum-force-difference", "1"),
    ],
)
def test_paired_cli_tolerances_cannot_be_weakened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reduce",
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "summary.json"),
            option,
            value,
        ],
    )
    with pytest.raises(ValueError, match="paired numerical tolerance was weakened"):
        reducer.main()


def test_finalization_and_bypass_work_are_counted() -> None:
    record = _record(1)
    for sample in record["generativeqc"]["warm_samples"]:
        sample["convergence"][0]["incremental_direct_jk"]["bypass_full_builds"] = 1
    work = reducer._incremental_work(record)
    assert work["anchor_full_builds"] == 3
    assert work["post_scf_full_builds"] == 6
    assert work["bypass_full_builds"] == 3
    assert work["full_builds"] == 12


@pytest.mark.parametrize(
    "mutation", ["protocol", "reference", "library", "source", "device", "allocation"]
)
def test_ks_samples_require_matched_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    monkeypatch.setattr(reducer, "KS_SAMPLES", (("off", 48, 1), ("on", 48, 1)))
    root = tmp_path / "ks"
    root.mkdir()
    for mode in ("off", "on"):
        record = {
            "schema": "issue1598.ks-cold-control.v1",
            "status": "measured",
            **_ks_identity(48, mode),
            **_ks_numerics(48),
            "complete_seconds": 1.0,
            "iterations": 2,
            "fock_builds": 2,
            "incremental_direct_jk": {"active": mode == "on"},
            "acceptance": {"gate": True},
        }
        if mode == "on":
            if mutation == "protocol":
                record["protocol"]["atoms"] = 96
            elif mutation == "reference":
                record["reference_sha256"] = "c" * 64
            elif mutation == "library":
                record["native_build"]["library_sha256"] = "c" * 64
            elif mutation == "source":
                record["native_build"]["probe"]["source_identity"] = "c" * 64
            elif mutation == "device":
                record["native_build"]["probe"]["device"]["name"] = "other"
            else:
                record["allocation"]["hostname"] = "other"
        (root / f"pbe0-48-{mode}-1.json").write_text(json.dumps(record))
        (root / f"pbe0-48-{mode}-1.outcome").write_text('{"exit_code":0,"attempt":1}')
    with pytest.raises(ValueError, match="identity|build/device"):
        reducer._ks_rows(tmp_path)


@pytest.mark.parametrize("phase", ["cold", "warm"])
@pytest.mark.parametrize("delta_builds", [0, 1])
@pytest.mark.parametrize("bypass_builds", [0, 1])
def test_quartet_denominators_exclude_uncounted_finalization(
    phase: str, delta_builds: int, bypass_builds: int
) -> None:
    record = _record(1)
    convergence = [
        record["generativeqc"]["cold_convergence"],
        *[s["convergence"] for s in record["generativeqc"]["warm_samples"]],
    ]
    for items in convergence:
        items[0]["incremental_direct_jk"].update(
            bypass_full_builds=bypass_builds,
            delta_builds=delta_builds,
            quartet_work_counters_valid=True,
            full_candidate_shell_quartets=150,
            full_rejected_shell_quartets=50,
            full_admitted_shell_quartets=100,
            delta_candidate_shell_quartets=150 * delta_builds,
            delta_rejected_shell_quartets=100 * delta_builds,
            delta_admitted_shell_quartets=50 * delta_builds,
            full_admitted_quartet_tiles=20,
            delta_admitted_quartet_tiles=10 * delta_builds,
        )
    work = reducer._incremental_work(record, phase=phase)
    count = 1 if phase == "cold" else 3
    assert work["full_builds"] == count * (3 + bypass_builds)
    assert work["anchor_full_builds"] == count
    assert work["post_scf_full_builds"] == 2 * count
    assert work["bypass_full_builds"] == bypass_builds * count
    assert work["quartet_work_scope"] == "SCF anchor/delta builds only"
    assert work["full_admitted_shell_quartets_per_build"] == 100
    assert work["full_admitted_quartet_tiles_per_build"] == 20
    expected = 0.5 if delta_builds else 0.0
    assert work["admitted_shell_quartet_reduction_fraction"] == expected
    assert work["admitted_quartet_tile_reduction_fraction"] == expected


@pytest.mark.parametrize("delta_builds", [0, 1])
def test_finalization_does_not_substitute_for_missing_anchor_work(
    delta_builds: int,
) -> None:
    record = _record(1)
    for sample in record["generativeqc"]["warm_samples"]:
        sample["convergence"][0]["incremental_direct_jk"].update(
            anchor_full_builds=0,
            delta_builds=delta_builds,
            quartet_work_counters_valid=True,
            full_admitted_shell_quartets=100,
            full_admitted_quartet_tiles=20,
        )
    with pytest.raises(ValueError, match="measurable anchor work"):
        reducer._incremental_work(record)


@pytest.mark.parametrize("atoms", [48, 96])
@pytest.mark.parametrize(
    "damage",
    [
        None,
        "energy_shift",
        "force_shift",
        "energy_nan",
        "force_nan",
        "energy_inf",
        "force_inf",
        "energy_null",
        "force_null",
        "energy_bool",
        "force_bool",
        "energy_vector",
        "force_short",
        "force_broadcast",
        "force_ragged",
        "unconverged",
        "converged_string",
        "native_failure",
        "native_status_bool",
        "iterations_zero",
        "fock_builds_negative",
    ],
)
def test_ks_acceptance_is_recomputed_from_retained_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, atoms: int, damage: str | None
) -> None:
    monkeypatch.setattr(reducer, "KS_SAMPLES", (("off", atoms, 1),))
    root = tmp_path / "ks"
    root.mkdir()
    record = {
        "schema": "issue1598.ks-cold-control.v1",
        "status": "measured",
        **_ks_identity(atoms),
        **_ks_numerics(atoms),
        "complete_seconds": 1.0,
        "iterations": 2,
        "fock_builds": 2,
        "incremental_direct_jk": {"active": False},
        "acceptance": {"gate": True, "energy_error": 0.0, "force_error": 0.0},
    }
    if damage == "energy_shift":
        record["energy"] += 1e-6
    elif damage == "force_shift":
        record["forces"][0][0] += 1e-5
    elif damage in ("energy_nan", "energy_inf", "energy_null", "energy_bool"):
        record["energy"] = {
            "energy_nan": float("nan"),
            "energy_inf": float("inf"),
            "energy_null": None,
            "energy_bool": True,
        }[damage]
    elif damage in ("force_nan", "force_inf", "force_bool"):
        record["forces"][0][0] = {
            "force_nan": float("nan"),
            "force_inf": float("inf"),
            "force_bool": True,
        }[damage]
    elif damage == "force_null":
        record["forces"] = None
    elif damage == "energy_vector":
        record["energy"] = [record["energy"]]
    elif damage == "force_short":
        record["forces"].pop()
    elif damage == "force_broadcast":
        record["forces"] = [record["forces"][0]]
    elif damage == "force_ragged":
        record["forces"][0].pop()
    elif damage == "unconverged":
        record["converged"] = False
    elif damage == "converged_string":
        record["converged"] = "true"
    elif damage == "native_failure":
        record["native_status"] = 1
    elif damage == "native_status_bool":
        record["native_status"] = False
    elif damage == "iterations_zero":
        record["iterations"] = 0
    elif damage == "fock_builds_negative":
        record["fock_builds"] = -1
    (root / f"pbe0-{atoms}-off-1.json").write_text(json.dumps(record))
    (root / f"pbe0-{atoms}-off-1.outcome").write_text('{"exit_code":0,"attempt":1}')
    if damage is not None:
        with pytest.raises((ValueError, TypeError)):
            reducer._ks_rows(tmp_path)
    else:
        rows, failures = reducer._ks_rows(tmp_path)
        assert not failures and len(rows) == 2
        assert rows[0]["recomputed_acceptance"] == {
            "energy_error": 0.0,
            "force_error": 0.0,
            "gate": True,
        }


@pytest.mark.parametrize("damage", ["missing", "duplicate", "moved", "failed", "nan"])
def test_ks_acceptance_requires_valid_unique_cold_oracle(damage: str) -> None:
    record = _ks_numerics(48)
    oracle = {
        **copy.deepcopy(record),
        "phase": "cold",
        "geometry": 0,
        "repeat": 0,
        "status": 0,
    }
    reference = {"records": [oracle]}
    if damage == "missing":
        reference["records"] = []
    elif damage == "duplicate":
        reference["records"].append(copy.deepcopy(oracle))
    elif damage == "moved":
        oracle["geometry"] = 1
    elif damage == "failed":
        oracle["converged"] = False
    else:
        oracle["energy"] = float("nan")
    with pytest.raises(ValueError):
        reducer._ks_acceptance(record, reference, 48)


@pytest.mark.parametrize(
    "state", ["", " M tracked.py", "M  staged.py", "?? untracked.py"]
)
def test_campaign_clean_guard_precedes_measurement(state: str) -> None:
    source = (
        ROOT / "benchmarks/run_issue1598_incremental_qualification.sh"
    ).read_text()
    start = source.index("require_clean_checkout() {")
    end = source.index("\n}\n", start) + 3
    result = subprocess.run(
        [
            "bash",
            "-c",
            f"set -eu\ngit() {{ printf '%s' {state!r}; }}\n"
            + source[start:end]
            + "\nrequire_clean_checkout\nprintf 'measurement-started'\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if state:
        assert result.returncode == 2
        assert "measurement-started" not in result.stdout
        assert "clean checkout" in result.stderr
    else:
        assert result.returncode == 0 and result.stdout == "measurement-started"
    assert source.index("require_clean_checkout\n") < source.index('mkdir -p "$output"')


@pytest.mark.parametrize("mode", ["baseline", "incremental"])
def test_dirty_measured_source_cannot_be_qualified(matrix: Path, mode: str) -> None:
    path = matrix / f"rhf/direct-12-{mode}-1.json"
    record = json.loads(path.read_text())
    record["environment"]["git"]["dirty"] = True
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="clean measured checkout"):
        _rows(matrix)


@pytest.mark.parametrize("phase", ["cold", "warm"])
def test_admitted_reduction_does_not_hide_candidate_or_rejected_work(
    phase: str,
) -> None:
    record = _record(1)
    for items in [
        record["generativeqc"]["cold_convergence"],
        *[s["convergence"] for s in record["generativeqc"]["warm_samples"]],
    ]:
        items[0]["incremental_direct_jk"].update(
            quartet_work_counters_valid=True,
            delta_builds=1,
            full_candidate_shell_quartets=100,
            full_admitted_shell_quartets=100,
            full_rejected_shell_quartets=0,
            delta_candidate_shell_quartets=100,
            delta_admitted_shell_quartets=50,
            delta_rejected_shell_quartets=50,
            full_admitted_quartet_tiles=20,
            delta_admitted_quartet_tiles=10,
        )
    work = reducer._incremental_work(record, phase=phase)
    count = 1 if phase == "cold" else 3
    assert (
        work["full_candidate_shell_quartets"]
        == work["delta_candidate_shell_quartets"]
        == 100 * count
    )
    assert work["delta_rejected_shell_quartets"] == 50 * count
    assert work["candidate_shell_quartet_reduction_fraction"] == 0
    assert work["admitted_shell_quartet_reduction_fraction"] == 0.5
    assert "shell_quartet_reduction_fraction" not in work


def test_invalid_quartet_counters_remain_unknown() -> None:
    work = reducer._incremental_work(_record(1))
    assert work["quartet_work_counters_valid"] is False
    assert work["full_candidate_shell_quartets"] is None
    assert work["admitted_shell_quartet_reduction_fraction"] is None
    assert work["recorded_quartet_counts"]["full_candidate_shell_quartets"] == 0


def test_inconsistent_quartet_partition_fails() -> None:
    record = _record(1)
    record["generativeqc"]["warm_samples"][0]["convergence"][0][
        "incremental_direct_jk"
    ].update(
        quartet_work_counters_valid=True,
        full_candidate_shell_quartets=10,
    )
    for sample in record["generativeqc"]["warm_samples"][1:]:
        sample["convergence"][0]["incremental_direct_jk"][
            "quartet_work_counters_valid"
        ] = True
    with pytest.raises(ValueError, match="counts disagree"):
        reducer._incremental_work(record)


@pytest.mark.parametrize(
    "damage",
    [
        None,
        "cadence",
        "threshold",
        "selector",
        "harness",
        "missing_environment",
        "missing_controller",
        "other_environment",
        "GENERATIVEQC_CUDA_KS_DEVICE_FINAL_VALIDATION",
        "GENERATIVEQC_CUDA_XC_EQUAL_SPIN",
    ],
)
def test_ks_pool_requires_controller_and_harness_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str | None
) -> None:
    monkeypatch.setattr(reducer, "KS_SAMPLES", (("off", 48, 1), ("on", 48, 1)))
    root = tmp_path / "ks"
    root.mkdir()
    for mode in ("off", "on"):
        record = {
            "schema": "issue1598.ks-cold-control.v1",
            "status": "measured",
            **_ks_identity(48, mode),
            **_ks_numerics(48),
            "complete_seconds": 1.0,
            "iterations": 2,
            "fock_builds": 2,
            "incremental_direct_jk": {"active": mode == "on"},
            "acceptance": {"gate": True},
        }
        if mode == "on":
            environment = record["environment"]
            if damage == "cadence":
                environment[
                    "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL"
                ] = "1"
            elif damage == "threshold":
                environment[
                    "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_DENSITY_RMS_THRESHOLD"
                ] = "1"
            elif damage == "selector":
                environment["GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK"] = "0"
            elif damage == "harness":
                record["harness_sha256"] = "d" * 64
            elif damage == "missing_environment":
                del record["environment"]
            elif damage == "missing_controller":
                del environment[
                    "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL"
                ]
            elif damage and damage.startswith("GENERATIVEQC_CUDA_"):
                environment[damage] = "0"
            elif damage == "other_environment":
                environment["GENERATIVEQC_DIFFERENT_POLICY"] = "1"
        (root / f"pbe0-48-{mode}-1.json").write_text(json.dumps(record))
        (root / f"pbe0-48-{mode}-1.outcome").write_text('{"exit_code":0,"attempt":1}')
    if damage:
        with pytest.raises(ValueError, match="controller|harness|build/device"):
            reducer._ks_rows(tmp_path)
    else:
        rows, failures = reducer._ks_rows(tmp_path)
        assert not failures and len(rows) == 4


@pytest.mark.parametrize("counter_state", ["valid", "unknown", "zero_denominator"])
@pytest.mark.parametrize("pair_state", ["matched", "partial", "failed"])
def test_reducer_cli_renders_explicit_work_without_losing_unknowns(
    tmp_path: Path, counter_state: str, pair_state: str
) -> None:
    for mode in ("baseline", "incremental"):
        for round in (1, 2):
            record = _record(round)
            if counter_state != "unknown":
                for items in [
                    record["generativeqc"]["cold_convergence"],
                    *[s["convergence"] for s in record["generativeqc"]["warm_samples"]],
                ]:
                    items[0]["iterations"] = 2
                    items[0]["incremental_direct_jk"].update(
                        quartet_work_counters_valid=True,
                        delta_builds=1,
                        full_candidate_shell_quartets=100,
                        full_admitted_shell_quartets=100
                        if counter_state == "valid"
                        else 0,
                        full_rejected_shell_quartets=0
                        if counter_state == "valid"
                        else 100,
                        delta_candidate_shell_quartets=100,
                        delta_admitted_shell_quartets=50,
                        delta_rejected_shell_quartets=50,
                        full_admitted_quartet_tiles=20
                        if counter_state == "valid"
                        else 0,
                        delta_admitted_quartet_tiles=10,
                    )
            failed = pair_state == "failed" or (
                pair_state == "partial" and mode == "incremental" and round == 2
            )
            _point(tmp_path, mode, round, None if failed else record)
    output = tmp_path / "summary.json"
    # Exercise the real CLI entry flow and file-based reduction on a bounded
    # matrix, without replacing the gates or row/console generation helpers.
    script = (
        "from tools import reduce_issue1598_incremental_qualification as r; "
        "r.POPULATIONS=('rhf',); r.SIZES=((12,96),); r.KS_SAMPLES=(); r.main()"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "--input",
            str(tmp_path),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "admitted_tile  admitted_shell  candidate_shell" in result.stdout
    payload = json.loads(output.read_text())
    per_round = [row for row in payload["hf_rows"] if isinstance(row["round"], int)]
    assert len(per_round) == {"matched": 2, "partial": 1, "failed": 0}[pair_state]
    assert payload["any_point_failed"] is (pair_state != "matched")
    if pair_state == "failed":
        assert not payload["all_warm_numerical_gates_passed"]
        assert len(payload["hf_failures"]) == 1
        assert len(payload["hf_failures"][0]["failed_points"]) == 4
        return
    work = per_round[0]["incremental_warm_work"]
    if counter_state == "valid":
        assert "50.000%" in result.stdout and "0.000%" in result.stdout
        assert work["admitted_shell_quartet_reduction_fraction"] == 0.5
        assert work["candidate_shell_quartet_reduction_fraction"] == 0.0
        assert "unknown" not in result.stdout
    else:
        assert "unknown" in result.stdout
        assert work["admitted_shell_quartet_reduction_fraction"] is None
        assert work["admitted_quartet_tile_reduction_fraction"] is None
        if counter_state == "unknown":
            assert work["candidate_shell_quartet_reduction_fraction"] is None
            assert "0.000%" not in result.stdout
        else:
            assert work["candidate_shell_quartet_reduction_fraction"] == 0.0
