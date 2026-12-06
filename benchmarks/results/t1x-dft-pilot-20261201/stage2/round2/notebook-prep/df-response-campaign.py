"""Qualify the F3 and F4 DF response actions before isolated endpoint pairing."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign
import importlib

f2 = importlib.import_module("f2-campaign")
LEASE = f2.LEASE
F3 = {"GENERATIVEQC_DIAG_DF_BATCHED_RESPONSE": "1"}
F4 = {"GENERATIVEQC_DIAG_DF_CAPACITY_SPECTRAL_TILE": "1"}
FROZEN_DF = {"energy_abs": 4e-8, "force_component_abs": 5e-5}


def rank_one(config, root):
    result = {}
    for arm, flags in (("previous", LEASE), ("batched", {**LEASE, **F3})):
        trace = root / f"rank-one-{arm}.jsonl"
        output = root / f"rank-one-{arm}.json"
        argv = [sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), "gqc",
                str(trace.with_suffix(".cache")), str(HERE / "f3-rank-one.py"), str(output), str(trace)]
        environment = {k: v for k, v in os.environ.items() if not k.startswith("GENERATIVEQC_DIAG_")}
        environment.update(THREADS="1", GENERATIVEQC_DF_TRACE=str(trace), **flags)
        with output.with_suffix(".log").open("x") as handle:
            subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT, env=environment, check=True)
        result[arm] = campaign.read(output)
    before, after = result["previous"], result["batched"]
    delta = f2.validate_pair({"id": "analytic-h2"}, 3, before, after, FROZEN_DF)
    campaign.write(root / "rank-one-parity.json", dict(result, endpoint_delta=delta))
    if (before["route"] != after["route"] or after["route"] != "fitted"
            or after["counts"]["response_spectral_occupied_rank"] != 1
            or not after["counts"]["response_spectral_batched_projected_slices"]):
        raise ValueError(f"rank-one spectral batching did not engage: {after['counts']}")


def verify(project, config, root, label):
    root.mkdir()
    frame = next(row for row in campaign.cohort(project) if row["id"].endswith("5941:9"))
    reports = []
    for level in (3, 5):
        limits = campaign.read(project / f"work-wb97x-589b5c1/stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"]["df"]
        incumbent, baseline = f2.run_case(project, config, root / f"base-L{level}", frame, level, LEASE)
        flags = F3 if label == "f3" else F4
        candidate, trace = f2.run_case(project, config, root / f"{label}-L{level}", frame, level,
                                       {**LEASE, **flags})
        delta = f2.validate_pair(frame, level, incumbent, candidate, limits)
        observed = trace["counters"]
        checks = {"level": level, "id": frame["id"], "baseline": baseline, "candidate": trace,
                  "endpoint_delta": delta}
        reports.append(checks)
        campaign.write(root / "response-checks.json", reports)
        if candidate["route"] != incumbent["route"] or candidate["route"] != "fitted":
            raise ValueError(f"{label} changed the fitted response route at L{level}")
        if label == "f3":
            if (not observed.get("response_full_rank_batched_ao_slices")
                    or not observed.get("response_spectral_batched_projected_slices")
                    or not observed.get("response_spectral_batched_weight_blocks")
                    or observed["response_spectral_batched_weight_slices"] % 64 == 0):
                raise ValueError(f"{label} did not cover both algebra branches and the tail at L{level}")
        else:
            constrained, squeezed = f2.run_case(
                project, config, root / f"{label}-squeezed-L{level}", frame, level,
                {**LEASE, **F4, "GENERATIVEQC_DIAG_DF_SPECTRAL_RETRY_COLUMNS": "64"},
            )
            reduced = squeezed["counters"]
            checks["squeezed"] = squeezed
            checks["squeezed_endpoint_delta"] = f2.validate_pair(frame, level, incumbent,
                                                                constrained, limits)
            campaign.write(root / "response-checks.json", reports)
            if (observed.get("response_spectral_executed_tile", 0) <= 64
                    or reduced.get("response_spectral_requested_tile") != observed.get("response_spectral_requested_tile")
                    or not reduced.get("response_ledger_panel_replans")
                    or not 0 < reduced.get("response_spectral_executed_tile", 0) <= 64
                    or reduced.get("response_spectral_workspace_bytes", 0) >= observed["response_spectral_workspace_bytes"]
                    or constrained["route"] != incumbent["route"]):
                raise ValueError(f"F4 squeezed-cap halving did not preserve the fitted route at L{level}")
    if label == "f3":
        rank_one(config, root)


def main():
    project, config, work = map(Path, sys.argv[1:4])
    label = sys.argv[4]
    if label not in ("f3", "f4"):
        raise ValueError(f"unknown spectral response probe: {label}")
    work.mkdir()
    verify(project, config, work / "engagement", label)
    configs = work / "configs.json"
    campaign.write(configs, {"base": str(config), "response": str(config)})
    campaign.BENCHMARKS[label] = ("response", "df", ("lease", label))
    campaign.pairing.ISOLATED_KNOBS.update({"lease": LEASE, "f3": F3, "f4": F4})
    campaign.BASE_KNOBS = ("lease",)
    campaign.PAIR_CHECK = f2.validate_pair
    sys.argv = [sys.argv[0], "--project", str(project), "--configs", str(configs),
                "--out", str(work / "paired"), "--step", label]
    campaign.main()


if __name__ == "__main__":
    main()
