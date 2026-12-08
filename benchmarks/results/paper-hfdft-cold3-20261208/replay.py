"""Replay the source-matched 2026-12-08 water-cluster cohort."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from benchmarks import paper_hfdft_replay as historical
from benchmarks.readme_cold_repeats import ARMS, aggregate
from benchmarks.readme_defaults import METHODS, SIZES
from benchmarks.readme_defaults_accuracy import errors
from benchmarks.readme_defaults_qualification import (
    ENVIRONMENT_REUSE_SCHEMA,
    identity,
    qualify,
)

ROOT = historical.ROOT
SOURCE = "5062123380a6ac96b69aa4990183b7bef0a7f279"
RUNNER = "ed46ab4bc173b9573fd36b2262cc601622b00c964f1a8d2c3c5d33c33ad28c4c"
ORACLE_PATH = ROOT / "benchmarks/results/readme-refresh-20261026/oracles.json.xz"
ORACLE_SHA256 = "d61a3e8ba0a8f8a8c08ee4c4b30c8e3e397e67863b8d75e7ba974e90cf0f85a4"
OLD_PROVENANCE = (
    ROOT / "benchmarks/results/paper-hfdft-cold3-20261120/h100/provenance.json.xz"
)
OLD_PROVENANCE_SHA256 = (
    "a4e4f7051353706029b38e568eeca9f3bf9f2a605113b6185d5a6402ebff8027"
)
INPUT_SHA256 = "0af4f6fd864abba07bb3aab529deaedf2541251844b5eb73273fd2cfdaf476c0"
DEVICES = {"h100": "H100", "rtx5090": "RTX 5090"}
TIMEOUTS = {"h100": 600, "rtx5090": 1800}
METRICS = (
    "energy_abs_per_atom_hartree",
    "force_max_abs_hartree_per_bohr",
    "force_rms_hartree_per_bohr",
)


def pinned_xz(path: Path, expected_sha256: str) -> dict | list[dict]:
    raw = path.read_bytes()
    if historical.digest(raw) != expected_sha256:
        raise ValueError(f"{path}: pinned bytes changed")
    return historical.read_xz(raw)


def authorized_reference(
    references: list[dict], historical_entries: dict, environments: list[dict]
) -> dict:
    # Retain the historical independently reviewed oracle inputs. This
    # campaign supplies its exact measurement package profiles to the same gate.
    entries = {}
    for ref in references:
        key = identity(ref)
        entry = historical_entries[key]
        entries[key] = {
            "source_revision": entry["source_revision"],
            "driver_sha256": entry["driver_sha256"],
            "scientific_inputs": entry["scientific_inputs"],
            "reference_packages": ref["environment"]["packages"],
            "measurement_packages": environments,
            "review": "Original reviewed orbitals, bases, charges, spin and geometries; "
            "runtime package identities reported for each frozen measurement arm.",
        }
    return {"schema": ENVIRONMENT_REUSE_SCHEMA, "entries": entries}


def analyze(
    payload: dict,
    provenance: dict,
    inputs: dict,
    references: list[dict],
    historical_entries: dict,
) -> tuple[dict, list[dict]]:
    device = payload["device"]
    expected = {
        (arm, method, mode, atoms, repeat)
        for arm in ARMS
        for method in METHODS
        for mode in ("direct", "df")
        for atoms in SIZES
        for repeat in range(3)
    }
    if (
        payload["schema"] != "generativeqc.paper-hfdft-raw.v1"
        or payload["prewarm_processes"] != 128
    ):
        raise ValueError("wrong formal collection protocol")
    if provenance["source_revision"] != SOURCE or provenance["runner_sha256"] != RUNNER:
        raise ValueError("provenance source/runner mismatch")
    records = payload["records"]
    historical.authenticate(records, payload["commands"], expected)
    rows = aggregate(records)
    device_uuids = set()
    measurement_packages = []
    for record in records:
        if record["source_revision"] != SOURCE or record["runner_sha256"] != RUNNER:
            raise ValueError("measured source or recorder differs")
        if record["arm"] == "standard":
            native = record["native_build"]
            if any(
                native[key] != provenance["native_build"][key]
                for key in ("source_identity", "library_sha256")
            ):
                raise ValueError("measured native identity differs")
        packages = record["environment"]["packages"]
        if record["arm"] == "gpu4pyscf" and (
            packages["gpu4pyscf"],
            packages["pyscf"],
        ) != ("1.9.0", "2.14.0"):
            raise ValueError("GPU4PySCF baseline differs")
        if packages not in measurement_packages:
            measurement_packages.append(packages)
        gpu = record["accelerator"]["nvidia_smi"]
        device_uuids.add(gpu["uuid"])
        if DEVICES[device] not in record["accelerator"]["name"]:
            raise ValueError("measured GPU model differs")
        if record["mode"] == "df":
            aux = inputs["files"][f"inputs/{record['method']}-auxiliary.json"]
            if record["auxiliary_input_sha256"] != aux["sha256"]:
                raise ValueError("frozen auxiliary input differs")
    if device_uuids != {provenance["device_uuid"]}:
        raise ValueError("measured GPU UUID differs")
    reuse = authorized_reference(references, historical_entries, measurement_packages)

    qualifications = {}
    by_repeat, by_pair = {}, {}
    for record in records:
        repeat = record["process_repeat"]
        by_repeat.setdefault(repeat, []).append(record)
        key = tuple(record[k] for k in ("method", "mode", "atoms", "process_repeat"))
        by_pair.setdefault(key, {})[record["arm"]] = record
    for repeat, group in by_repeat.items():
        for check in qualify(group, references, reference_reuse=reuse):
            key = tuple(check[k] for k in ("method", "mode", "atoms", "arm")) + (
                repeat,
            )
            qualifications[key] = check["status"]
    if set(qualifications.values()) - {"qualified", "failed"}:
        raise ValueError("some completed processes lack numerical qualification")

    pair_agreement = {metric: 0.0 for metric in METRICS}
    pair_failures = []
    for key, pair in by_pair.items():
        for native, reference in zip(
            pair["standard"]["samples"], pair["gpu4pyscf"]["samples"], strict=True
        ):
            delta = errors(native["energy"], native["forces"], reference, key[2])
            for metric in METRICS:
                pair_agreement[metric] = max(pair_agreement[metric], delta[metric])
            if not delta["passed"]:
                pair_failures.append([*key, native["phase"], native["repeat"], delta])

    medians = {tuple(row["key"]): row for row in rows}
    comparisons = []
    for method in METHODS:
        for mode in ("direct", "df"):
            for atoms in SIZES:
                key = (method, mode, atoms)
                qualified = all(
                    qualifications[(*key, arm, repeat)] == "qualified"
                    for arm in ARMS
                    for repeat in range(3)
                )
                native, reference = (medians[(arm, *key)] for arm in ARMS)
                comparisons.append(
                    {
                        "method": method,
                        "mode": mode,
                        "atoms": atoms,
                        "qualified": qualified,
                        **{
                            phase: reference[phase]["median"] / native[phase]["median"]
                            for phase in ("cold", "warm")
                        },
                    }
                )
    wins = {}
    for label, population in (
        ("all", comparisons),
        ("qualified", [x for x in comparisons if x["qualified"]]),
    ):
        wins[label] = {
            phase: {
                name: sum(test(row[phase]) for row in population)
                for name, test in (
                    ("wins", lambda x: x > 1),
                    ("ties", lambda x: x == 1),
                    ("losses", lambda x: x < 1),
                )
            }
            for phase in ("cold", "warm")
        }
    failed = Counter(
        key[:3] for key, status in qualifications.items() if status == "failed"
    )
    for t in (
        provenance["native_build"]["source_identity"],
        provenance["native_build"]["library_sha256"],
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", t):
            raise ValueError("invalid native hash")
    return {
        "source_revision": SOURCE,
        "device": device,
        "formal_processes": len(records),
        "formal_endpoints": sum(len(r["samples"]) for r in records),
        "qualification": dict(Counter(qualifications.values())),
        "independent_failure_workloads": [[*k, v] for k, v in sorted(failed.items())],
        "paired_agreement": pair_agreement,
        "paired_gate_failures": pair_failures,
        "wins": wins,
        "comparisons": comparisons,
    }, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).parent
    )
    args = parser.parse_args()
    refs = pinned_xz(ORACLE_PATH, ORACLE_SHA256)
    old = pinned_xz(OLD_PROVENANCE, OLD_PROVENANCE_SHA256)["reference_reuse"]["entries"]
    inputs = pinned_xz(args.directory / "inputs.json.xz", INPUT_SHA256)
    for device in DEVICES:
        folder = args.directory / device
        manifest = json.loads((folder / "publication.json").read_bytes())
        stored = historical.publication_files(folder, manifest)
        from tools.generativeqc_validation.publication import validate_publication

        validate_publication(manifest, stored)
        payload = historical.read_xz(stored["samples.json.xz"])
        provenance = json.loads(stored["provenance.json"])
        protocol = (args.directory / "PROTOCOL.md").read_bytes()
        if historical.digest(protocol) != provenance["protocol_sha256"]:
            raise ValueError(f"{device}: registered protocol bytes differ")
        if provenance["launcher"]["process_timeout_seconds"] != TIMEOUTS[device]:
            raise ValueError(f"{device}: acquisition used a different process limit")
        actual, _ = analyze(payload, provenance, inputs, refs, old)
        if payload["device"] != device or actual != json.loads(stored["summary.json"]):
            raise ValueError(f"{device}: published summary differs from raw evidence")
        print(
            json.dumps(
                {key: value for key, value in actual.items() if key != "comparisons"},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
