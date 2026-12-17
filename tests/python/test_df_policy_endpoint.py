"""Scientific reference admission must fail before permissive NumPy arithmetic."""

import gzip
import hashlib
import json
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.df_policy_endpoint import (
    CASES,
    endpoint_errors,
    read_reference_bytes,
    require_frozen_checkpoint_geometry,
)

EVIDENCE = (
    Path(__file__).resolve().parents[2] / "benchmarks/results/issue377-379-df/gpu4pyscf"
)

# This is the explicit retained-oracle inventory, not every executable workload.
# New qualification-only endpoints need fresh independent reference generation.
# Never discover this list from existing files: losing a retained fixture must
# still fail the gate instead of silently reducing coverage.
RETAINED_REFERENCE_AOS = (96, 192, 384, 768)


def test_frozen_benchmark_checkpoint_rejects_changed_geometry() -> None:
    manifest = SimpleNamespace(
        items=({"model": {"geometry_hash": "source"}, "controls": "different"},)
    )
    require_frozen_checkpoint_geometry(manifest, "source")
    with pytest.raises(RuntimeError, match="checkpoint geometry differs"):
        require_frozen_checkpoint_geometry(manifest, "target")


def reference_inputs(aos: typing.Any) -> typing.Any:
    """Reuse the versioned independent results without loading a native backend."""
    reference = json.loads(read_reference_bytes(EVIDENCE / f"{CASES[aos]}.json"))
    metadata = json.loads(json.dumps(reference["vibeqc"]["cold_convergence"]))
    for row in metadata:
        for role in ("orbital", "auxiliary"):
            electrons = row["basis_metadata"][role]["electrons"]
            for key, value in electrons.items():
                if isinstance(value, list):
                    electrons[key] = tuple(value)
    return reference, (
        aos,
        np.asarray(reference["gpu4pyscf"]["energies_hartree"]),
        np.asarray(reference["gpu4pyscf"]["forces_hartree_per_bohr"]),
        [row["basis_metadata"] for row in metadata],
    )


@pytest.mark.parametrize("encoding", ["plain", "gzip", "historical-path"])
def test_reference_storage_preserves_expanded_identity(
    tmp_path: Path, encoding: str
) -> None:
    original = b'{\n  "energy": -76.12345678901234\n}\n'
    requested = tmp_path / "reference.json"
    stored = requested
    data = original
    if encoding != "plain":
        stored = requested.with_suffix(".json.gz")
        data = gzip.compress(original, mtime=0)
        if encoding == "gzip":
            requested = stored
    stored.write_bytes(data)
    restored = read_reference_bytes(requested)
    assert restored == original
    assert hashlib.sha256(restored).digest() == hashlib.sha256(original).digest()


def test_reference_storage_never_masks_existing_corrupt_json(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_bytes(b"invalid JSON")
    path.with_suffix(".json.gz").write_bytes(gzip.compress(b"{}", mtime=0))
    with pytest.raises(json.JSONDecodeError):
        json.loads(read_reference_bytes(path))


@pytest.mark.parametrize("explicit", [False, True])
def test_reference_storage_rejects_corrupt_gzip(tmp_path: Path, explicit: bool) -> None:
    path = tmp_path / "reference.json"
    packed = path.with_suffix(".json.gz")
    packed.write_bytes(b"invalid gzip")
    with pytest.raises(gzip.BadGzipFile):
        read_reference_bytes(packed if explicit else path)


def test_reference_storage_missing_oracle_does_not_select_other_files(
    tmp_path: Path,
) -> None:
    (tmp_path / "other.json.gz").write_bytes(gzip.compress(b"{}", mtime=0))
    with pytest.raises(FileNotFoundError):
        read_reference_bytes(tmp_path / "reference.json")


@pytest.mark.parametrize(
    "controls",
    [
        {"dense": {"GENERATIVEQC_DF_FINAL_EXCHANGE": "dense"}},
        {"dense": {"CUDA_VISIBLE_DEVICES": "0"}, "auto": {"CUDA_VISIBLE_DEVICES": "0"}},
        {"unknown": {}},
    ],
)
def test_coupled_policies_reject_incomplete_or_non_schedule_arms(
    controls: typing.Any,
    monkeypatch: typing.Any,
    tmp_path: typing.Any,
    capsys: typing.Any,
) -> None:
    """Reject settings that could leak between arms or change scheduler visibility."""
    from benchmarks.df_policy_endpoint import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "df_policy_endpoint",
            "--aos",
            "768",
            "--output",
            str(tmp_path / "run.json"),
            "--control",
            "GENERATIVEQC_DF_SEED_EXCHANGE",
            "--policies",
            "dense",
            "auto",
            "--policy-controls",
            json.dumps(controls),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "policy-controls" in capsys.readouterr().err


@pytest.mark.parametrize("side", ("actual", "reference"))
@pytest.mark.parametrize("bad", ("shape", "nan", "inf"))
def test_cpu_reference_endpoint_checks_reject_bad_arrays(
    side: typing.Any, bad: typing.Any
) -> None:
    arrays = [np.zeros(1), np.zeros((1, 2, 3)), np.zeros(1), np.zeros((1, 2, 3))]
    index = 1 if side == "actual" else 3
    if bad == "shape":
        arrays[index] = np.zeros((1, 1, 3))
    else:
        arrays[index][0, 0, 0] = float(bad)
    with pytest.raises(RuntimeError, match="arrays are invalid"):
        endpoint_errors(*arrays)


def test_cpu_reference_endpoint_energy_only_and_force_errors() -> None:
    assert endpoint_errors([1.0], None, [1.25], None) == (0.25, None)
    assert endpoint_errors([1.0], [[[1.0, 2.0, 3.0]]], [1.25], [[[1.0, 1.5, 3.0]]]) == (
        0.25,
        0.5,
    )
