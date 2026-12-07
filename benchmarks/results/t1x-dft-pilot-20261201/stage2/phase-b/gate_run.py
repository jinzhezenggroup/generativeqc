"""Run or analyze the registered stage-two entry gate without changing its worker or estimator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

HERE = Path(__file__).resolve().parents[2]
TREATMENTS = {"tune": ("df", "direct"), "dev": ("df",)}
ENGINES = ("gqc", "gpu4pyscf")
LEVELS = (3, 5)
MANIFEST_SHA = "de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf"
DEV_SHA = "0ccb0a2756447e823704435f5d13f32d2f8d60276fcbcc374f3a90df11112300"
WORKER_SHA = "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2"
RECORD_FILES = ("summary.json", "records.jsonl")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path: Path) -> dict | list:
    return json.loads(path.read_text())


def write(path: Path, value: object) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def manifests() -> dict:
    # The wrapper verifies both manifests and the frozen worker/estimator files
    # before reaching this function. Check the worker again at Python entry.
    if digest(HERE / "stream/dft_stream.py") != WORKER_SHA:
        raise ValueError("worker SHA-256 differs from the registered goal")
    original_path = HERE / "manifest-v3.json"
    dev_path = HERE / "stage2/devset-v1.json"
    if digest(original_path) != MANIFEST_SHA or digest(dev_path) != DEV_SHA:
        raise ValueError("benchmark or development manifest checksum differs from the registered files")
    original, dev = read(original_path), read(dev_path)
    if dev["original_manifest_sha256"] != MANIFEST_SHA or dev["bins"] != original["bins"]:
        raise ValueError("the registered manifests disagree")
    occupied = {row["stream"] for block in original["blocks"].values() for row in block}
    rows = dev["blocks"]["dev"]
    names = {row["stream"] for row in rows}
    if len(rows) != 180 or len(names) != 180 or names & occupied:
        raise ValueError("development streams differ from the isolated cohort")
    if any(len(row["samples"]) != 20 for row in rows):
        raise ValueError("development stream does not have 20 counted configurations")
    return {
        "tune": original,
        "dev": {
            "published_configurations_per_bin": dev["eligible_configurations_per_bin"],
            "published_reactions_per_bin": dev["eligible_reactions_per_bin"],
            "blocks": {"dev": rows},
        },
    }


def expected(manifest: dict, block: str) -> dict:
    return {row["stream"]: [sample["id"] for sample in row["samples"]]
            for row in manifest["blocks"][block]}


def verify_inputs(inputs: Path, manifest: dict, block: str) -> None:
    # Only indexed tune/development coordinates are checked or sent to workers.
    # The t1x-v3 geometry dictionary also contains the reserved streams.
    targets = manifest["blocks"][block]
    if (inputs / f"{block}-streams.txt").read_text().split() != [row["stream"] for row in targets]:
        raise ValueError(f"{block} stream list differs from manifest order")
    geometries = read(inputs / "geometries.json")
    for row in targets:
        stream = row["stream"]
        geometry = geometries[stream]
        samples = row["samples"]
        ids = (inputs / "ids" / f"{stream.replace('/', '__')}.txt").read_text().split()
        if ids != [sample["id"] for sample in samples] or len(set(ids)) != len(ids):
            raise ValueError(f"{stream} counted IDs differ from the manifest")
        if geometry["symbols"] != row["symbols"] or geometry["units"] != "angstrom":
            raise ValueError(f"{stream} basis geometry metadata differs from the manifest")
        for sample in samples:
            sid = sample["id"]
            coords = geometry["samples"][sid]
            if sid == geometry["warmup"] or len(coords) != len(row["symbols"]):
                raise ValueError(f"{sid} invalid counted geometry")
            if any(len(xyz) != 3 or not all(map(math.isfinite, xyz)) for xyz in coords):
                raise ValueError(f"{sid} invalid Cartesian coordinates")
            payload = b"".join(struct.pack("<3d", *xyz) for xyz in coords)
            if hashlib.sha256(payload).hexdigest() != sample["coord_sha256"]:
                raise ValueError(f"{sid} coordinate hash differs from manifest")


def gate_file(block: str, level: int) -> Path:
    name = "gates-tune.json" if block == "tune" else f"gates-measure-wb97x-l{level}-589b5c1.json"
    return HERE / "stream" / name


def clean_env() -> dict:
    controls = {"CACHE_ROOT", "GQC_CONV", "NLC_GRID", "RESIDUALS", "STEP_SAMPLER", "THREADS", "WARMUP"}
    return {key: value for key, value in os.environ.items() if key not in controls}


def build_identity(args: argparse.Namespace) -> dict:
    cfg = read(args.config)
    source = Path(cfg["source"]).resolve()
    library = Path(cfg["library_file"]).resolve()
    pinned = Path(cfg["arm_environment"]["gqc"]["GENERATIVEQC_LIBRARY"]).resolve()
    if Path("/tmp") not in source.parents or Path("/tmp") not in library.parents:  # noqa: S108
        raise ValueError("the gate build must execute from container-local source and library")
    if cfg["source_revision"] != args.revision or library != pinned:
        raise ValueError("unexpected gate source revision or native library")
    if digest(library) != cfg["library_sha256"]:
        raise ValueError("native library checksum differs from the campaign config")
    acceptance = read(args.acceptance)
    if any(acceptance.get(key) != cfg[key] for key in ("library_sha256", "native_source_identity")):
        raise ValueError("gate acceptance belongs to a different library")
    replacement_passed = (
        acceptance.get("status") == "PASS"
        and acceptance.get("source_revision") == args.revision
        and all(acceptance.get(part, {}).get("status") == "PASS" for part in ("A", "B", "C"))
    )
    if acceptance.get("aot_audit") != "PASS" and not replacement_passed:
        raise ValueError("gate build requires the full AOT audit or passing A/B/C receipts")
    env = {**clean_env(), **cfg["environment"], **cfg["arm_environment"]["gqc"]}
    snippet = (
        "import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); "
        "lib.generativeqc_get_source_identity.restype=ctypes.c_char_p; "
        "print(lib.generativeqc_get_source_identity().decode())"
    )
    identity = subprocess.check_output(
        [cfg["interpreters"]["gqc"], "-I", "-B", "-c", snippet, str(library)],
        cwd=source, env=env, text=True,
    ).strip()
    if identity != cfg["native_source_identity"]:
        raise ValueError("loaded native identity differs from the campaign config")
    return {"revision": args.revision, "native_source_identity": identity,
            "library_sha256": cfg["library_sha256"], "config_sha256": digest(args.config),
            "acceptance_sha256": digest(args.acceptance), "worker_sha256": WORKER_SHA}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def window(ledger: Path, node: str, label: str, out: Path) -> Iterator[None]:
    start = utc()
    (out / f"{label}.started").write_text(start + "\n")
    status = 1
    try:
        yield
        status = 0
    except subprocess.CalledProcessError as error:
        status = error.returncode
        raise
    finally:
        finish = utc()
        record = f"{start}\t{finish}\t{node}\ts2r1-{label}\t{status}\n"
        with ledger.open("a") as stream:
            stream.write(record)
        (out / f"{label}.window").write_text(record)


def run(args: argparse.Namespace) -> None:
    registry = manifests()
    inputs = {"tune": args.root / "inputs/t1x-v3", "dev": args.root / "stage2/devset-v1"}
    for block in TREATMENTS:
        verify_inputs(inputs[block], registry[block], block)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision) or not re.fullmatch(r"[\w.-]+", args.node):
        raise ValueError("pass the full C2 revision and notebook placement node")
    if not args.acceptance.is_file():
        raise ValueError("supply the accepted C2 build receipt")
    if Path("/tmp") not in args.out.resolve().parents:  # noqa: S108
        raise ValueError("gate output and caches must be on the notebook's local disk")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(devices) != 1 or "H100" not in devices[0]:
        raise ValueError(f"expected one H100 on the approved notebook: {devices}")
    args.out.mkdir()
    write(args.out / "build-identity.json", build_identity(args))
    ledger = args.root / "wb97x-20261203/windows.txt"
    for block, treatments in TREATMENTS.items():
        for level in LEVELS:
            active = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
            ).strip()
            if active:
                raise ValueError("another GPU process is present before the gate window")
            label = f"gate-{args.revision[:7]}-{block}-l{level}"
            env = {**clean_env(), "THREADS": "1"}
            if block == "tune":
                env["RESIDUALS"] = "1"
            arms = ",".join(f"{engine}:{jk}" for jk in treatments for engine in ENGINES)
            target = args.out / f"{block}-l{level}"
            argv = [sys.executable, "-I", "-B", str(HERE / "remote/launch_streams_checked.py"), "run",
                    str(HERE / "stream/run_streams.py"), str(HERE / "container-baseline.json"),
                    str(args.out / f"{label}.environment.jsonl"),
                    str(args.config), str(inputs[block]), str(args.root / "inputs/basis"), block,
                    "wb97x", str(level), str(gate_file(block, level)), str(target), "default", arms]
            write(args.out / f"{label}.command.json", argv)
            with window(ledger, args.node, label, args.out), (args.out / f"{label}.log").open("x") as log:
                subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def pack(args: argparse.Namespace) -> None:
    """Prepare an off-GPU handoff. Keep caches and engine stdout on the notebook."""
    with tarfile.open(args.bundle, "x:gz") as bundle:
        for name in ("build-identity.json", *[p.name for p in args.results.glob("gate-*")]):
            bundle.add(args.results / name, arcname=name, recursive=False)
        for block in TREATMENTS:
            for level in LEVELS:
                root = args.results / f"{block}-l{level}"
                for path in [root / "runs.json", *(p for filename in RECORD_FILES
                                                    for p in sorted(root.glob(f"*/{filename}")))]:
                    bundle.add(path, arcname=path.relative_to(args.results), recursive=False)


def analyze(args: argparse.Namespace) -> None:
    registry = manifests()
    sys.path.insert(0, str(HERE / "stream"))
    import engine_agreement
    import ks_execution_readback
    import preliminary_estimate
    import stream_analyze

    build = read(args.results / "build-identity.json")
    if build["worker_sha256"] != WORKER_SHA or build["revision"] != args.revision:
        raise ValueError("analysis input is from a different build or worker")
    args.out.mkdir()
    outcomes = {}
    diagnostics = {}
    for block, treatments in TREATMENTS.items():
        manifest = registry[block]
        manifest_path = args.out / f"{block}-estimator-manifest.json"
        write(manifest_path, manifest)
        wanted = expected(manifest, block)
        expected_arms = {f"{engine}-{jk}" for jk in treatments for engine in ENGINES}
        for level in LEVELS:
            step = f"{block}-l{level}"
            path = args.results / step
            runs = read(path / "runs.json")
            recorded = {(row["stream"], row["arm"].replace(":", "-")) for row in runs}
            if (recorded != {(sid, arm) for sid in wanted for arm in expected_arms}
                    or len(runs) != len(recorded) or any(row["returncode"] for row in runs)):
                raise ValueError(f"{step} incomplete or failed process ledger")
            arms = stream_analyze.load(path)
            if arms.keys() != expected_arms:
                raise ValueError(f"{step} wrong arms")
            for name, streams in arms.items():
                if streams.keys() != wanted.keys():
                    raise ValueError(f"{step} {name} missing or extra stream")
                gates = read(gate_file(block, level))
                for stream, item in streams.items():
                    if [row["id"] for row in item["production"]] != wanted[stream]:
                        raise ValueError(f"{step} {name} {stream} counted records differ")
                    summary = item["summary"]
                    if summary.get("warmup") or summary["gates"] != gates:
                        raise ValueError(f"{step} {name} {stream} wrong gates or warm-up")

            out = args.out / f"{step}-analysis.json"
            stream_analyze.main(str(path), str(manifest_path), block, str(out))
            estimate_path = args.out / f"{step}-estimate.json"
            preliminary_estimate.main(str(out), str(manifest_path), block, str(estimate_path))
            estimate = read(estimate_path)
            caps = read(HERE / f"stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"]
            agreement = engine_agreement.agreement(arms, caps)
            write(args.out / f"{step}-agreement.json", {jk: agreement[jk] for jk in treatments})
            outcomes[step] = {}
            diagnostics[step] = {}
            for jk in treatments:
                records = [row for stream in arms[f"gqc-{jk}"].values() for row in stream["records"]]
                unavailable_selections = []
                for row in records:
                    try:
                        ks_execution_readback.execution_observation(
                            row, f"gqc-{jk}", require_shared_gate=True
                        )
                    except ValueError as error:
                        unavailable_selections.append({"id": row["id"], "reason": str(error)})
                write(args.out / f"{step}-gqc-{jk}-execution-missing.json", unavailable_selections)
                diagnostics[step][jk] = {
                    "records": len(records),
                    "missing_stage_fock_builds": sum(
                        any(row.get(key) is None for key in (
                            "mixed_stage_fock_builds", "strict_stage_fock_builds", "post_scf_fock_builds"
                        ))
                        for row in records
                    ),
                    "missing_fock_builds": sum(row.get("fock_builds") is None for row in records),
                    "diagnostic_errors": sum("diagnostic_errors" in row for row in records),
                    "unavailable_execution_selections": len(unavailable_selections),
                }
            for jk in treatments:
                values = agreement[jk]["per_structure"]
                incomplete = [
                    sid for ids in wanted.values() for sid in ids
                    if values.get(sid, {}).get("energy_abs") is None
                    or values.get(sid, {}).get("force_component_max_abs") is None
                ]
                exceedances = agreement[jk]["exceedances"]["ids"]
                key = f"gqc-{jk}_over_gpu4pyscf-{jk}__throughput"
                lower = estimate["ratios"].get(key, {}).get("ci95", [None])[0]
                outcomes[step][jk] = {
                    "lower": lower, "passes_throughput": lower is not None and lower > 1.2,
                    "passes_caps": not incomplete and not exceedances,
                    "unavailable": incomplete, "exceedances": exceedances,
                }
    passed = all(row["passes_throughput"] and row["passes_caps"]
                 for step in outcomes.values() for row in step.values())
    diagnostic_totals = {}
    for arms in diagnostics.values():
        for arm in arms.values():
            for key, count in arm.items():
                diagnostic_totals[key] = diagnostic_totals.get(key, 0) + count
    diagnostics_pass = all(count == 0 for key, count in diagnostic_totals.items() if key != "records")
    passed = passed and diagnostics_pass
    write(args.out / "gate-result.json", {
        "pass": passed, "build": build, "criteria": outcomes,
        "diagnostics_pass": diagnostics_pass, "diagnostic_totals": diagnostic_totals,
        "diagnostics": diagnostics,
    })
    if not passed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    timing = actions.add_parser("run")
    for name in ("root", "config", "acceptance", "out"):
        timing.add_argument(f"--{name}", type=Path, required=True)
    timing.add_argument("--node", required=True)
    timing.add_argument("--revision", required=True)
    timing.set_defaults(function=run)
    package = actions.add_parser("pack")
    package.add_argument("--results", type=Path, required=True)
    package.add_argument("--bundle", type=Path, required=True)
    package.set_defaults(function=pack)
    reduction = actions.add_parser("analyze")
    reduction.add_argument("--results", type=Path, required=True)
    reduction.add_argument("--out", type=Path, required=True)
    reduction.add_argument("--revision", required=True)
    reduction.set_defaults(function=analyze)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
