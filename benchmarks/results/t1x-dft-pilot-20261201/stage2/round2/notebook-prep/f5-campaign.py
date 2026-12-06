"""Try the identical-order spatial grouping and redundant preparation probes."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign

f2 = importlib.import_module("f2-campaign")
F5B = {"GENERATIVEQC_DIAG_KS_DEVICE_GRID_GROUPS": "1"}
F5B_VERIFY = {"GENERATIVEQC_DIAG_KS_VERIFY_GRID_GROUPS": "1"}
F5C = {"GENERATIVEQC_DIAG_KS_LAZY_CORE_GUESS": "1",
       "GENERATIVEQC_DIAG_KS_REUSE_ONE_ELECTRON": "1"}


def check_bits(row, level, before, after, caps):
    differences = [key for key in ("energy", "forces", "ks_history")
                   if json.dumps(before[key], sort_keys=True) != json.dumps(after[key], sort_keys=True)]
    delta = campaign.compare(after, before)
    if differences:
        raise ValueError(f"{row['id']} L{level} differs in {', '.join(differences)}: {delta}")
    return f2.validate_pair(row, level, before, after, caps)


def verify(project, config, root, label, kind, controls):
    tests = []
    flags = {**F5B, **F5B_VERIFY} if label == "f5b" else F5C
    for level in (3, 5):
        mode = "gqc" if kind == "df" else "gqc-direct"
        caps = campaign.read(project / f"work-wb97x-589b5c1/stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"][kind]
        for row in controls:
            rid = row["id"].split(":")[-1]
            prior, base_trace = f2.run_case(project, config, root / f"{label}-{kind}-{rid}-L{level}-base",
                                            row, level, {}, mode=mode)
            result, probe_trace = f2.run_case(project, config, root / f"{label}-{kind}-{rid}-L{level}-probe",
                                              row, level, flags, mode=mode)
            values = probe_trace["progress_values"]
            if label == "f5b":
                engaged = "diagnostic_xc_spatial_groups:diagnostic_device_group_points" in values
            else:
                engaged = "diagnostic_ks_initial_guess:diagnostic_core_guess_deferred" in values
                if kind == "df" and row["role"] == "fitted":
                    engaged &= "diagnostic_df_one_electron_reuse:diagnostic_one_electron_reused" in values
            try:
                if not engaged:
                    raise ValueError(f"{label} did not engage on {row['id']} {kind} L{level}")
                if result["route"] != prior["route"] or result["gates"] != prior["gates"]:
                    raise ValueError(f"{label} changed route or proof on {row['id']} {kind} L{level}")
                check_bits(row, level, prior, result, caps)
            except ValueError as error:
                failure = str(error)
            else:
                failure = None
            tests.append(dict(id=row["id"], level=level, engaged=engaged, error=failure,
                              endpoint_delta=campaign.compare(result, prior), trace=probe_trace,
                              baseline=base_trace))
            campaign.write(root / f"{label}-{kind}-preflight.json", tests)
    return all(row["error"] is None for row in tests)


def main():
    project, config, work = map(Path, sys.argv[1:])
    work.mkdir()
    tests = work / "engagement"
    tests.mkdir()
    controls = [row for row in campaign.cohort(project) if row["id"].endswith(("5941:9", "5941:1941"))]
    configs = work / "configs.json"
    campaign.write(configs, {"base": str(config), "setup": str(config)})
    campaign.PAIR_CHECK = check_bits
    dispositions = {}
    for label, switches in (("f5b", F5B), ("f5c", F5C)):
        campaign.pairing.ISOLATED_KNOBS[label] = switches
        for mode in ("df", "direct"):
            stage = f"{label}-{mode}"
            try:
                qualified = verify(project, config, tests, label, mode, controls)
                if qualified:
                    campaign.BENCHMARKS[stage] = ("setup", mode, (label,))
                    sys.argv = [sys.argv[0], "--project", str(project), "--configs", str(configs),
                                "--out", str(work / stage), "--step", stage]
                    campaign.main()
            except (ValueError, subprocess.CalledProcessError) as error:
                dispositions[stage] = {"status": "rejected", "error": str(error)}
            else:
                dispositions[stage] = {"status": "paired" if qualified else "preflight rejected"}
            campaign.write(work / "dispositions.json", dispositions)


if __name__ == "__main__":
    main()
