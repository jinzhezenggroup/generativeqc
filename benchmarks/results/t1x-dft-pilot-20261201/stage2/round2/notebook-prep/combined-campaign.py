"""Pair the accepted diagnostic switches on a common promoted master."""

from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign

f2 = importlib.import_module("f2-campaign")
d1 = importlib.import_module("d1-beta-campaign")

SWITCHES = {
    "f1": f2.LEASE,
    "f2": f2.DENSE_PACK,
    "f3": {"GENERATIVEQC_DIAG_DF_BATCHED_RESPONSE": "1"},
    "f4": {"GENERATIVEQC_DIAG_DF_CAPACITY_SPECTRAL_TILE": "1"},
    "f5b": {"GENERATIVEQC_DIAG_KS_DEVICE_GRID_GROUPS": "1"},
    "f5c": {"GENERATIVEQC_DIAG_KS_LAZY_CORE_GUESS": "1",
            "GENERATIVEQC_DIAG_KS_REUSE_ONE_ELECTRON": "1"},
    "d1": {d1.GEOMETRY: "1"},
}


def readback(base, work):
    revision = campaign.read(base)["source_revision"]
    argv = [sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(base), "gqc",
            str(work / "baseline.cache"), str(HERE / "verify_build.py"), str(base), revision]
    with (work / "baseline-native.json").open("x") as output:
        subprocess.run(argv, stdout=output, check=True)


def validate_routes(work, jk, controls):
    raw = campaign.read(work / "paired/trace-receipts.json")
    summaries = {(r["id"], r["level"]): r for r in campaign.read(work / "paired/summary.json")}
    roles = {row["id"]: row["role"] for row in controls}
    valid = []
    for level_text, fixtures in raw.items():
        level = int(level_text)
        for row in fixtures:
            sid = row["id"]
            recorded = summaries[(sid, level)]
            baseline = row["baseline_attribution"]
            candidate = row["candidate_attribution"]
            counts = sorted({rep["candidate"]["fock_builds"] for rep in recorded["pairs"]})
            for label, trace in (("base", baseline), ("candidate", candidate)):
                regions = trace["regions"]
                count = trace["counters"].get("geometry_rys_recompute_actions", 0)
                replay = any(region.startswith("lr_gpu_replay/") for region in regions)
                valid.append(dict(id=sid, level=level, arm=label, fock_builds=counts,
                                  geometry_rys_recompute_actions=count, gpu_replay=replay))
                campaign.write(work / "route-receipt.json", valid)
                if jk == "direct" and (replay or (count > 0) != (label == "candidate")):
                    raise ValueError(f"unexpected Direct radial route on {sid} {label} L{level}")
                if jk == "df" and replay != (roles[sid] == "exact"):
                    raise ValueError(f"unexpected promoted DF replay route on {sid} {label} L{level}")


def main():
    project, config, work, baseline = map(Path, sys.argv[1:5])
    kind, enabled = sys.argv[5:]
    if kind not in ("df", "direct"):
        raise ValueError(f"invalid combined diagonalization arm: {kind}")
    items = tuple(enabled.split(","))
    if not all(item in SWITCHES for item in items):
        raise ValueError(f"unknown combined switch: {enabled}")
    work.mkdir()
    readback(baseline, work)
    configs = work / "configs.json"
    campaign.write(configs, {"base": str(baseline), "candidate": str(config)})
    campaign.pairing.ISOLATED_KNOBS.update(SWITCHES)
    campaign.PAIR_CHECK = f2.validate_pair if kind == "df" else d1.validate_pair
    stage = "round2-combined"
    campaign.BENCHMARKS[stage] = ("candidate", kind, items)
    sys.argv = [sys.argv[0], "--project", str(project), "--configs", str(configs),
                "--out", str(work / "paired"), "--step", stage]
    campaign.main()
    validate_routes(work, kind, campaign.cohort(project))


if __name__ == "__main__":
    main()
