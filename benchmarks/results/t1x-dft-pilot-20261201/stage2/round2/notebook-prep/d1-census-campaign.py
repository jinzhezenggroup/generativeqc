"""Audit the canonical AO quartet inventory of the entire Direct cohort."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign


def main():
    project, config, work = map(Path, sys.argv[1:])
    work.mkdir()
    cases = campaign.cohort(project)
    if len(cases) != 21:
        raise ValueError("D1 census requires 21 registered counted controls")
    receipt = []
    for level in (3, 5):
        for index, row in enumerate(cases):
            case = work / f"L{level}-{index:02d}"
            case.mkdir()
            command = [sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), "gqc",
                       str(case / "cold.cache"), str(HERE / "profile_one.py"), str(project),
                       str(project / "work-wb97x-589b5c1"), str(case / "result"), "gqc-direct",
                       row["stream"], str(level), row["id"], "plain"]
            environment = {
                k: v for k, v in os.environ.items()
                if not k.startswith(("GENERATIVEQC_DIAG", "GENERATIVEQC_DF_TRACE",
                                     "GENERATIVEQC_DF_PROGRESS_TRACE", "GENERATIVEQC_DF_HOST_TRACE"))
            }
            environment.update(THREADS="1", GENERATIVEQC_DIAGNOSTIC_GEOMETRY_RYS_LR=str(case / "action"))
            campaign.write(case / "command.json", command)
            with (case / "run.log").open("x") as log:
                subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
            with (case / "reduced.json").open("x") as stream, (case / "reduce.log").open("x") as errors:
                completed = subprocess.run(
                    [sys.executable, "-B", str(HERE / "read-d1-alpha.py"), str(case), row["id"], str(level)],
                    stdout=stream, stderr=errors, check=False,
                )
            if (case / "reduced.json").stat().st_size:
                result = json.loads((case / "reduced.json").read_text())
                receipt.append(result)
                campaign.write(work / "quartet-inventory.json", receipt)
            completed.check_returncode()
            for path in case.glob("action.*.bin"):
                path.unlink()


if __name__ == "__main__":
    main()
