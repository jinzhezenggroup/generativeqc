"""Run paired, counted stage-two H100 diagnostics from container-local storage."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

DIAGNOSTIC_PREFIX = "GENERATIVEQC_DIAG_"
ISOLATED_KNOBS = {
    "P1a": {"GENERATIVEQC_DIAG_BOUNDED_ERF": "1"},
    "P1b-df": {
        "GENERATIVEQC_DIAG_ERF_REPLAY": "df",
        "GENERATIVEQC_DIAG_ERF_REPLAY_POPULATE": "component",
    },
    "P1b-df-shared": {
        "GENERATIVEQC_DIAG_ERF_REPLAY": "df",
        "GENERATIVEQC_DIAG_ERF_REPLAY_POPULATE": "shared",
    },
    "P1b-df-shared-audit": {
        "GENERATIVEQC_DIAG_ERF_REPLAY": "df",
        "GENERATIVEQC_DIAG_ERF_REPLAY_POPULATE": "shared-audit",
    },
    "P1b-direct-control": {"GENERATIVEQC_DIAG_ERF_REPLAY": "direct-control"},
    "P2": {"GENERATIVEQC_DIAG_EARLY_ERF_REFUSAL": "1"},
    "P3-raw": {"GENERATIVEQC_DIAG_ERF_RAW_LEASE": "1"},
    "P3-tile": {"GENERATIVEQC_DIAG_ERF_RESPONSE_TILE_128": "1"},
    "P3-both": {
        "GENERATIVEQC_DIAG_ERF_RAW_LEASE": "1",
        "GENERATIVEQC_DIAG_ERF_RESPONSE_TILE_128": "1",
    },
    "P4-attribution": {},
    "P4-paired": {"GENERATIVEQC_DIAG_PAIRED_RAW_DF": "1"},
    "P5": {"GENERATIVEQC_DIAG_COMPACT_DIRECT_XC": "1"},
}
TUNE = "C6H12O/rxn5941"
TUNE_FRAMES = {f"t1x:{TUNE}:{index}" for index in (0, 9, 1941)}


def counted_cases(root: Path, development: Path, controls: Path) -> list[tuple[str, str]]:
    manifest_bytes = (root / "prep-out/manifest-v3.json").read_bytes()
    dev = json.loads(development.read_text())
    if hashlib.sha256(manifest_bytes).hexdigest() != dev["original_manifest_sha256"]:
        raise ValueError("benchmark manifest differs from the registered manifest")
    blocks = json.loads(manifest_bytes)["blocks"]
    reserved = {row["stream"] for name in ("measure", "extension") for row in blocks[name]}
    tune = {row["stream"]: row for row in blocks["tune"]}
    dev_streams = {row["stream"]: row for row in dev["blocks"]["dev"]}
    if dev_streams.keys() & (reserved | tune.keys()) or TUNE in reserved or TUNE not in tune:
        raise ValueError("development or tune streams overlap a reserved cohort")
    allowed = {
        stream: {sample["id"] for sample in entry["samples"]}
        for stream, entry in dev_streams.items()
    }
    allowed[TUNE] = TUNE_FRAMES & {sample["id"] for sample in tune[TUNE]["samples"]}
    control_ids = {row["id"] for row in json.loads(controls.read_text())}
    mandatory_ids = control_ids | TUNE_FRAMES

    with gzip.open(root / "stage2/phase-a/cases.json.gz", "rt") as handle:
        staged = json.load(handle)
    selected: dict[str, str] = {}
    exact_dev = set()
    for stream, entry in sorted(staged.items()):
        for row in entry["frames"]:
            sid = row["id"]
            positive = "dev-exact" in row["labels"]
            if sid not in mandatory_ids and not positive:
                continue
            if (stream not in allowed or sid not in allowed[stream] or sid in selected
                    or sid.endswith(":warmup") or sid == entry["warmup"]
                    or sid not in entry["geometries"]):
                raise ValueError(f"invalid counted diagnostic geometry {sid}")
            selected[sid] = stream
            if positive and stream in dev_streams:
                exact_dev.add(sid)
    if len(control_ids) != 8 or len(exact_dev) != 54 or not mandatory_ids <= selected.keys():
        raise ValueError("the staged geometry inventory differs from the phase-A receipts")
    return sorted(selected.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prototype", choices=ISOLATED_KNOBS, required=True)
    parser.add_argument("--arm", choices=("gqc", "gpu4pyscf"), default="gqc")
    parser.add_argument("--jk", choices=("df", "direct", "mixed"), required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--trace-only", action="store_true")
    args = parser.parse_args()
    if args.prototype in {"P4-attribution", "P1b-df-shared-audit"} and not args.trace_only:
        parser.error("this prototype is a trace-only diagnostic")
    if (args.prototype.startswith("P1b-df") or args.prototype == "P4-paired") and args.jk != "df":
        parser.error("this prototype requires the DF arm")
    if args.prototype in {"P1b-direct-control", "P5"} and args.jk != "direct":
        parser.error("this prototype requires the Direct arm")
    if (args.jk == "mixed" or args.arm != "gqc") and ISOLATED_KNOBS[args.prototype]:
        parser.error("prototype switches require a GenerativeQC endpoint")
    if args.repeat < 3 and not args.trace_only:
        parser.error("plain paired timing requires at least three repetitions")
    output = args.output.resolve()
    container_tmp = Path("/tmp")  # noqa: S108 - validate the notebook mount, never create it
    if container_tmp not in output.parents:
        parser.error("endpoint data and caches must stay under container-local /tmp")

    knobs = ISOLATED_KNOBS[args.prototype]
    configs = {"base": args.base_config, "candidate": args.candidate_config}
    for auth in configs.values():
        cfg = json.loads(auth.read_text())
        possible_overrides = cfg["environment"].keys() | cfg["arm_environment"][args.arm].keys()
        if any(key.startswith(DIAGNOSTIC_PREFIX) for key in possible_overrides):
            parser.error("use the pair runner to set diagnostic switches")

    cases = counted_cases(args.root, args.development, args.controls)
    clean_environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith((DIAGNOSTIC_PREFIX, "GENERATIVEQC_DF_TRACE"))
        and key not in {"GENERATIVEQC_DF_PROGRESS_TRACE", "GENERATIVEQC_DF_HOST_TRACE"}
    }
    clean_environment["THREADS"] = "1"
    args.root = args.root.resolve()
    args.work = args.work.resolve()
    mode = "gqc" if args.arm == "gqc" else "g4p"
    if args.jk == "direct":
        mode += "-direct"
    elif args.jk == "mixed":
        mode = "mixed"
    counter = 0
    output.mkdir()
    with (output / "commands.jsonl").open("x", buffering=1) as log:
        for ((sid, stream), level, repetition) in itertools.product(
                cases, (3, 5), range(1 if args.trace_only else args.repeat)):
            pair = ("candidate", "base") if repetition % 2 else ("base", "candidate")
            for variant in pair:
                counter += 1
                target = output / f"{counter:06d}"
                trace = "trace" if args.trace_only else "plain"
                config = configs[variant].resolve()
                command = [
                    sys.executable, "-I", str(args.work / "stream/arm_exec.py"), str(config),
                    args.arm, str(target.with_suffix(".cache")), str(args.worker.resolve()),
                    str(args.root), str(args.work), str(target), mode, stream, str(level),
                    sid, trace,
                ]
                switch = knobs if variant == "candidate" else {}
                entry = {
                    "id": sid, "level": level, "repetition": repetition, "variant": variant,
                    "trace": trace, "switches": switch, "command": command,
                }
                print(json.dumps(dict(entry, status="start")), file=log)
                result = subprocess.run(
                    command, cwd=output, env={**clean_environment, **switch}, check=False,
                )
                print(json.dumps(dict(entry, exit=result.returncode, status="finish")), file=log)
                result.check_returncode()


if __name__ == "__main__":
    main()
