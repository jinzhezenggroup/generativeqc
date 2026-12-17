"""Host orchestration and parser fixtures; these are not cold GPU measurements."""

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from generativeqc_compiler.common.evidence import canonical_hash
from generativeqc_compiler.common.performance import assess_comparison

from benchmarks.pbe0_xc_cold_pairs import digest, observe_process
from tools.generativeqc_validation.record import load_publication_record

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "benchmarks/results/pbe0-xc-tiles-20261006"


def fixture_record() -> tuple[dict[str, Any], dict[str, Any]]:
    """Reuse immutable vectors/work as parser fixtures without relabelling data."""
    original = load_publication_record(BUNDLE, role="samples", name="pairs-48.json")
    reference = load_publication_record(BUNDLE, role="input", name="reference-48.json")
    observations = []
    for geometry in (0, 1):
        source = next(
            r
            for r in original["samples"]
            if r["selection"] == "baseline"
            and int(r["phase"] == "moved-warm") == geometry
        )
        for arm in ("baseline", "candidate"):
            diagnostic = deepcopy(source["diagnostics"])
            nonce = f"synthetic-{geometry}-{arm}"
            endpoint = {
                "nonce": nonce,
                "pid": 222 + len(observations),
                "ppid": 111,
                "selection": arm,
                "geometry": geometry,
                "energy": diagnostic["energy"],
                "forces": diagnostic["forces"],
                "synchronized": True,
            }
            worker = {
                k: diagnostic[k]
                for k in (
                    "iterations",
                    "fock_builds",
                    "native_ks_diagnostic",
                    "native_scf_ao_work",
                    "native_force_work_raw",
                    "native_force_components",
                )
            }
            worker["native_ks_diagnostic"]["coulomb_exchange_work"] = {
                "complete": True,
                "coulomb_applications": worker["fock_builds"],
                "exchange_applications": worker["fock_builds"],
            }
            # The vectors are immutable fixtures. These process/solve receipts
            # are explicitly synthetic cold observations, not relabelled runs.
            worker["iterations"] = worker["fock_builds"] = 2
            worker["initial_guess"] = None
            worker["restart_origin"] = "cold"
            ks = worker["native_ks_diagnostic"]
            ks["initial_density_used"] = False
            ks["fock_builds"] = 2
            first = deepcopy(ks["history"][0])
            first.update(iteration=1, energy_change=None)
            last = deepcopy(first)
            last.update(iteration=2, energy_change=1e-13)
            ks["history"] = [first, last]
            ks["coulomb_exchange_work"].update(
                coulomb_applications=2, exchange_applications=2
            )
            worker["native_scf_ao_work"]["xc_evaluations"] = 2
            state = f"cuda-ks:{len(observations) + 1}:1:2"
            worker["precision"] = {
                "requested_mode": "fp64",
                "effective_bits": 64,
                "strict_refinement_applied": False,
                "complete": True,
                "operator_inventory_complete": True,
                "operator_work_counters_valid": True,
                "refinement_iterations": 0,
                "mixed_stage_fock_builds": 0,
                "execution_retries": 0,
                "conversion_count": 0,
                "fallback_count": 0,
                "strict_stage_fock_builds": 2,
                "post_scf_fock_builds": 0,
                "final_residual_audits": 1,
                "returned_state_identity": state,
                "scf_fock_timeline": [
                    {
                        "kind": "strict_fock",
                        "sequence": i - 1,
                        "iteration": i,
                        "state": state,
                        "phase": "scf",
                        "count": 1,
                    }
                    for i in (1, 2)
                ]
                + [
                    {
                        "kind": "final_audit",
                        "sequence": 2,
                        "iteration": 2,
                        "state": state,
                        "phase": "finalization",
                        "count": 1,
                    }
                ],
                "operators": [
                    {
                        "name": name,
                        "storage": "fp64",
                        "compute": "fp64",
                        "accumulation": "fp64",
                        "reduction": "fp64",
                        "arithmetic_mode": "strict",
                        "count": 2,
                    }
                    for name in ("coulomb_j", "exchange_k", "xc")
                ],
            }
            worker.update(
                status="complete",
                endpoint=endpoint,
                protocol=reference["protocol"],
                native_build=deepcopy(original["native_build"]),
                warm_start_requested=False,
                item_status=0,
                converged=True,
                worker_sha256="synthetic-worker",
                sdk_source_head="synthetic-sdk",
                warm_start_used=False,
                warm_start_fallback=False,
                allocation={
                    "slurm_job_id": "host-fixture",
                    "batch_job_name": None,
                    "cuda_visible_devices": "synthetic",
                    "nvidia_visible_devices": None,
                },
            )
            observations.append(
                {
                    "nonce": nonce,
                    "child_pid": endpoint["pid"],
                    "launcher_pid": endpoint["pid"],
                    "process_lineage": "direct",
                    "parent_pid": 111,
                    "launch_started": 10.0,
                    "endpoint_received": 11.0,
                    "process_completed": 12.0,
                    "seconds": 2.0,
                    "delivery_seconds": 1.0,
                    "process_seconds": 2.0,
                    "exit_code": 0,
                    "timeout": False,
                    "endpoint": endpoint,
                    "worker": worker,
                    "selection": arm,
                    "geometry": geometry,
                    "pair": 0,
                    "workload": "energy-plus-force",
                    "synchronized": True,
                    "inputs_hash": canonical_hash(
                        {
                            "protocol": reference["protocol"],
                            "geometry": geometry,
                            "density_scope": "fresh process, owner and density",
                        }
                    ),
                }
            )
    record = {
        "schema": "generativeqc.pbe0-xc-point-family-cold.v1",
        "stage": "complete",
        "protocol": reference["protocol"],
        "repeats": 1,
        "feasibility": True,
        "expected_native_identity": original["native_build"]["probe"][
            "source_identity"
        ],
        "observations": observations,
        "manifest": {
            "worker_sha256": "synthetic-worker",
            "sdk_source_head": "synthetic-sdk",
            "native_identity": original["native_build"]["probe"]["source_identity"],
            "library_path": original["native_build"]["library_path"],
            "library_sha256": original["native_build"]["library_sha256"],
        },
    }
    record["assessments"] = {
        str(g): assess_comparison([r for r in observations if r["geometry"] == g])
        for g in (0, 1)
    }
    return record, reference


def test_large_artifact_hash_is_streamed(tmp_path: Path) -> None:
    payload = b"artifact\x00" * (1 << 19)
    path = tmp_path / "artifact.so"
    path.write_bytes(payload)
    assert digest(path) == hashlib.sha256(payload).hexdigest()


def command(tmp_path: Path, nonce: str, mode: str = "normal") -> list[str]:
    path = tmp_path / "synthetic_worker.py"
    path.write_text(
        """import json,os,sys,time
nonce,mode=sys.argv[1:]
if mode=='timeout':time.sleep(30)
if mode=='malformed':
 print('PBE_COLD_ENDPOINT={',flush=True);time.sleep(30)
time.sleep(.03)
e={'nonce':nonce,'pid':os.getpid(),'ppid':os.getppid(),'synchronized':True}
print('PBE_COLD_ENDPOINT='+json.dumps(e),flush=True)
time.sleep(.12)
print('PBE_COLD_RESULT='+json.dumps({'status':'complete','endpoint':e}),flush=True)
sys.exit(1 if mode=='failed' else 0)
""",
        encoding="utf-8",
    )
    return [sys.executable, str(path), nonce, mode]


def test_fresh_process_timing_includes_audit_and_cleanup(tmp_path: Path) -> None:
    rows = [
        observe_process(command(tmp_path, nonce), nonce=nonce, timeout=5)
        for nonce in ("first", "second")
    ]
    assert all(
        r["child_pid"] != os.getpid() and r["synchronized"] and r["exit_code"] == 0
        for r in rows
    )
    assert rows[0]["child_pid"] != rows[1]["child_pid"]
    assert all(r["seconds"] >= r["delivery_seconds"] + 0.08 for r in rows)


@pytest.mark.parametrize("mode", ("timeout", "malformed", "failed"))
def test_failed_child_is_reaped_and_cannot_claim_sync(
    tmp_path: Path, mode: str
) -> None:
    row = observe_process(
        command(tmp_path, "failure", mode),
        nonce="failure",
        timeout=0.3 if mode == "timeout" else 5,
    )
    assert row["exit_code"] is not None and row["synchronized"] is False
    if mode == "timeout":
        assert row["timeout"] is True
    elif mode == "malformed":
        assert row["parse_error"] == "malformed endpoint"
    else:
        assert row["exit_code"] == 1


def test_missing_executable_retains_failed_observation(tmp_path: Path) -> None:
    row = observe_process([str(tmp_path / "nonexistent")], nonce="missing", timeout=1)
    assert row["spawn_error"] and row["child_pid"] is None and not row["synchronized"]


def test_collector_consumer_is_not_shadowed_by_frozen_sdk(tmp_path: Path) -> None:
    sdk = tmp_path / "sdk"
    (sdk / "tools").mkdir(parents=True)
    (sdk / "tools/__init__.py").write_text("")
    script = """import importlib.util,sys
from pathlib import Path
from typing import Any
sdk,root=sys.argv[1:];sys.path[:0]=[sdk,str(Path(root)/'python'),root]
p=Path(root)/'benchmarks/pbe0_xc_cold_pairs.py'
s=importlib.util.spec_from_file_location('collector',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
c=m.load_consumer();assert Path(c.__file__)==Path(root)/'tools/generativeqc_validation/pbe0_xc_cold.py'
"""
    subprocess.run(
        [sys.executable, "-c", script, str(sdk), str(ROOT)], check=True, timeout=15
    )


def collector_args(tmp_path: Path, output: Path) -> list[str]:
    _, reference = fixture_record()
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    (tmp_path / "basis.json").write_text("synthetic basis")
    (tmp_path / "library.so").write_text("synthetic library")
    return [
        "collector",
        "--atoms",
        "48",
        "--basis-file",
        str(tmp_path / "basis.json"),
        "--reference",
        str(tmp_path / "reference.json"),
        "--sdk-source",
        str(ROOT),
        "--library",
        str(tmp_path / "library.so"),
        "--expected-native-identity",
        "synthetic-native",
        "--output",
        str(output),
        "--feasibility",
        "--repeats",
        "1",
    ]


def host_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "host-fixture")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "host-fixture")


@pytest.mark.parametrize("optimization", ("-O", "-OO"))
@pytest.mark.parametrize(
    "module",
    ("benchmarks.pbe0_xc_cold_pairs", "tools.generativeqc_validation.pbe0_xc_cold"),
)
def test_optimized_python_cannot_collect_or_validate(
    module: str, optimization: str
) -> None:
    result = subprocess.run(
        [sys.executable, optimization, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode != 0
    assert "requires Python without -O/-OO" in result.stderr


@pytest.mark.parametrize("token", ("NaN", "Infinity", "-Infinity", "1e999"))
def test_nonfinite_worker_json_retains_serializable_failure(token: str) -> None:
    script = (
        "import time;print('PBE_COLD_ENDPOINT={\"bad\":' + "
        + repr(token)
        + " + '}',flush=True);time.sleep(30)"
    )
    row = observe_process([sys.executable, "-c", script], nonce="bad", timeout=5)
    assert row["parse_error"] == "malformed endpoint"
    assert row["synchronized"] is False and row["exit_code"] is not None
    json.dumps(row, allow_nan=False)
