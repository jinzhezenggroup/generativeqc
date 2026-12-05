"""Calculate the internal stage-2 entry bound using completed L3 records."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(sys.argv[1])
WORK = ROOT / "work-wb97x-589b5c1"
RUN = ROOT / "runs/measure-wb97x-l3-589b5c1/measure"
ROUTES = ROOT / "analysis/measure-wb97x-589b5c1-postmeasure/routes-l3.jsonl"
MANIFEST = ROOT / "prep-out/manifest-v3.json"
ORIGINAL = ROOT / "analysis/measure-wb97x-l3-589b5c1/stream_analyze.json"
sys.path[:0] = [str(WORK / "stream"), str(ROOT / "pytools")]
import stream_analyze as frozen

ARM = "gqc-df"
REF = "gpu4pyscf-df"
KEY = f"{ARM}_over_{REF}__throughput"
THRESHOLD = 1.03
manifest = json.loads(MANIFEST.read_text())
arms = frozen.load(RUN)
reports = {arm: frozen.arm_report(streams) for arm, streams in arms.items()}
recorded = json.loads(ORIGINAL.read_text())["dataset_estimate"]["ratios"][KEY]
routes = [json.loads(line) for line in ROUTES.read_text().splitlines()]
production = [x for x in routes if x["role"] == "production"]
route_keys = {(x["stream"], x["id"]) for x in production}
assert len(route_keys) == len(production) == 1200
assert route_keys == {(stream, row["id"]) for stream, item in arms[ARM].items() for row in item["production"]}
exact = [x for x in production if x["route"] == "exact"]
assert len(exact) == 16
edits = {}
for row in exact:
    name, sid = row["stream"], row["id"]
    a, b = (next(x for x in arms[arm][name]["production"] if x["id"] == sid) for arm in (ARM, REF))
    assert a["passed"] and b["passed"] and a["seconds"] == row["timed_seconds"]
    edits.setdefault(name, {})[sid] = (a["seconds"], b["seconds"])
current_r = sum(a for stream in edits.values() for a, _ in stream.values()) / sum(
    b for stream in edits.values() for _, b in stream.values()
)
tested = []

def evaluate(r):
    replacement = dict(arms[ARM])
    for name, stream in edits.items():
        item = arms[ARM][name]
        summary = deepcopy(item["summary"])
        summary["end_to_end_seconds"] += sum(r * b - a for a, b in stream.values())
        production = [
            {**row, "seconds": r * stream[row["id"]][1]} if row["id"] in stream else row
            for row in item["production"]
        ]
        replacement[name] = {**item, "summary": summary, "production": production}
    data = frozen.dataset_estimate({**reports, ARM: frozen.arm_report(replacement)}, manifest, "measure")
    result = {"r": r, **data["ratios"][KEY]}
    tested.append(result)
    print(f"R={r:.9g} lower={result['ci95'][0]:.12g}", flush=True)
    return result

at_one = evaluate(1.0)
at_current = evaluate(current_r)
observed = frozen.dataset_estimate(reports, manifest, "measure")["ratios"][KEY]
assert observed == recorded, (observed, recorded)
lo, hi = 0, int(current_r * 100) + 1
assert evaluate(lo / 100)["ci95"][0] >= THRESHOLD
assert evaluate(hi / 100)["ci95"][0] < THRESHOLD
while hi - lo > 1:
    middle = (lo + hi) // 2
    if evaluate(middle / 100)["ci95"][0] >= THRESHOLD:
        lo = middle
    else:
        hi = middle
best, first_above = (next(row for row in tested if row["r"] == n / 100) for n in (lo, hi))
result = {
    "scope": "internal projection, time-only substitution on completed L3 records",
    "r_star": best, "first_failing_cent": first_above, "required_lower_bound": THRESHOLD,
    "exact_production_count": len(exact), "current_ratio_of_mean_times": current_r,
    "projected_at_one": at_one, "projected_at_current_ratio": at_current,
    "observed_with_original_times": observed, "evaluations": tested,
    "bootstrap": {"draws": frozen.BOOTSTRAP, "seed": frozen.BOOTSTRAP_SEED},
    "inputs": {str(path): sha256(path.read_bytes()).hexdigest()
               for path in (ROUTES, MANIFEST, ORIGINAL, WORK / "stream/stream_analyze.py")},
}
Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
