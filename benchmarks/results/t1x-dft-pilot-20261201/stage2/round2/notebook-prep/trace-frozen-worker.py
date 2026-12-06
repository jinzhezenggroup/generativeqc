"""Attach per-call native trace files to an untimed run of the frozen worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

WORKER_SHA256 = "8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de"


def option(args, spelling):
    i = args.index(spelling)
    return args[i + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--trace-out", required=True, type=Path)
    parser.add_argument("--native-receipt", required=True, type=Path)
    parser.add_argument("--cohort", choices=("tune-smoke", "final-measurement"), required=True)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    worker = args.worker.resolve()
    if hashlib.sha256(worker.read_bytes()).hexdigest() != WORKER_SHA256:
        raise ValueError("registered worker checksum differs")
    native = json.loads(args.native_receipt.read_text())
    argv = args.worker_args
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if option(argv, "--engine") != "gqc" or "--energy-only" in argv:
        raise ValueError("native route readback requires the GQC energy-and-force worker")
    traces = args.trace_out.resolve()
    traces.mkdir()
    library = Path(os.environ["GENERATIVEQC_LIBRARY"]).resolve()
    if library != Path(native["library"]).resolve():
        raise ValueError("worker and native readback resolve different libraries")

    # The same calculator and unchanged worker execute all calls. This wrapper
    # scopes only observational trace destinations to the individual call.
    from generativeqc import PrecisionCalculator

    singlepoint = PrecisionCalculator.singlepoint
    calls = []

    def traced(self, *positional, **keyword):
        index = len(calls)
        trace = f"{index:03d}-cuda.jsonl"
        progress = f"{index:03d}-progress.jsonl"
        calls.append({"trace": trace, "progress": progress})
        controls = {"GENERATIVEQC_DF_TRACE": trace, "GENERATIVEQC_DF_PROGRESS_TRACE": progress}
        saved = {name: os.environ.get(name) for name in controls}
        os.environ.update({name: str(traces / filename) for name, filename in controls.items()})
        try:
            return singlepoint(self, *positional, **keyword)
        finally:
            for name, prior in saved.items():
                if prior is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = prior

    PrecisionCalculator.singlepoint = traced
    sys.argv = [str(worker), *argv]
    try:
        runpy.run_path(str(worker), run_name="__main__")
    finally:
        PrecisionCalculator.singlepoint = singlepoint

    records = Path(option(argv, "--out")) / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    if len(rows) != len(calls):
        raise ValueError(f"worker returned {len(rows)} records for {len(calls)} traced calls")
    for call, row in zip(calls, rows, strict=True):
        call.update({k: row.get(k) for k in ("id", "role", "status", "fock_builds")})
    (traces / "index.json").write_text(json.dumps({
        "cohort": args.cohort, "worker_sha256": WORKER_SHA256,
        "source_revision": native["revision"], "library_sha256": native["sha256"],
        "native_source_identity": native["native_identity"],
        "worker_records_sha256": hashlib.sha256(records.read_bytes()).hexdigest(),
        "method": option(argv, "--method"), "arm": "gqc-" + option(argv, "--jk"),
        "level": int(option(argv, "--grid-level")), "stream": option(argv, "--stream"),
        "calls": calls,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
