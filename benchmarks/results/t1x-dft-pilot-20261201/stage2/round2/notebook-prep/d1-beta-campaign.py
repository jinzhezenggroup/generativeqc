"""Check the prepared Rys route and pair its complete Direct endpoints with P5."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign

GEOMETRY = "GENERATIVEQC_DIAG_DIRECT_GEOMETRY_RYS_LR"
OMEGA_PARITY = "GENERATIVEQC_DIAG_GEOMETRY_LR_PARITY"


def validate_pair(row, level, incumbent, candidate, caps):
    delta = campaign.compare(candidate, incumbent)
    if (delta["energy_abs"] > 1e-10 or delta["force_component_abs"] > caps["force_component_abs"]
            or any(incumbent[k] != candidate[k] for k in ("iterations", "fock_builds", "converged"))
            or candidate["converged"] is not True):
        raise ValueError(f"paired D1-beta physical acceptance failed for {row['id']} L{level}: {delta}")
    return delta


def alternate_omega(project, config, work, controls):
    work.mkdir()
    frame = next(row for row in controls if row["id"].endswith("5941:9"))
    results = []
    engine = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("GENERATIVEQC_DIAG_", "GENERATIVEQC_DF_TRACE",
                             "GENERATIVEQC_DF_HOST_TRACE", "GENERATIVEQC_DF_PROGRESS_TRACE"))
    }
    for level in (3, 5):
        directory = work / f"L{level}"
        directory.mkdir()
        native_receipt = directory / "matrix-parity.json"
        argv = [
            sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config),
            "gqc", str(directory / "cold.cache"), str(HERE / "profile_one.py"),
            str(project), str(project / "work-wb97x-589b5c1"), str(directory / "result"),
            "gqc-direct", frame["stream"], str(level), frame["id"], "plain",
        ]
        enabled = {**engine, GEOMETRY: "1", OMEGA_PARITY: str(native_receipt), "THREADS": "1"}
        campaign.write(directory / "command.json", {"argv": argv, "switch": GEOMETRY})
        with (directory / "run.log").open("x") as handle:
            subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT, env=enabled, check=True)
        matrix = campaign.read(native_receipt)
        if (matrix["omega"] != 0.2 or
                any(not math.isfinite(matrix[k]) or not 0 <= matrix[k] <= 1e-10
                    for k in ("max_abs", "relative_frobenius"))):
            raise ValueError(f"alternate erf matrix did not agree on L{level}: {matrix}")
        results.append(dict(level=level, id=frame["id"], **matrix))
        campaign.write(work / "alternate-omega.json", results)


def main():
    project, config, output = map(Path, sys.argv[1:])
    output.mkdir()
    controls = campaign.cohort(project)
    if len(controls) != 21:
        raise ValueError("D1-beta requires the registered 21-case cohort")
    alternate_omega(project, config, output / "engagement", controls)
    configs = output / "configs.json"
    campaign.write(configs, {"base": str(config), "d1-beta": str(config)})
    campaign.BENCHMARKS["d1-beta"] = ("d1-beta", "direct", ("D1-beta",))
    campaign.pairing.ISOLATED_KNOBS["D1-beta"] = {GEOMETRY: "1"}
    campaign.PAIR_CHECK = validate_pair
    sys.argv = [sys.argv[0], "--project", str(project), "--configs", str(configs),
                "--out", str(output / "paired"), "--step", "d1-beta"]
    campaign.main()
    traces = campaign.read(output / "paired/trace-receipts.json")
    for level, records in traces.items():
        for row in records:
            baseline = row["baseline_attribution"]["counters"]
            candidate = row["candidate_attribution"]["counters"]
            regions = row["candidate_attribution"]["regions"]
            if (baseline.get("geometry_rys_recompute_actions")
                    or not candidate.get("geometry_rys_recompute_actions")
                    or any(key.startswith("lr_gpu_replay/") for key in regions)):
                raise ValueError(f"D1-beta recomputation engagement failed for {row['id']} L{level}")


if __name__ == "__main__":
    main()
