import gzip
import json
from collections import defaultdict
from pathlib import Path
import sys

r = Path(sys.argv[1])
p = r / "stage2/phase-a"
dev = r / "stage2/devset-v1"
rows = [json.loads(line) for line in (p / "predictor.jsonl").read_text().splitlines()]
by_stream = defaultdict(list)
for row in rows:
    by_stream[row["stream"]].append(row)
manifest = json.loads((r / "prep-out/manifest-v3.json").read_text())
blocks = {key:{entry["stream"] for entry in rows} for key, rows in manifest["blocks"].items()}
forbidden = blocks["measure"] | blocks["extension"] | blocks["tune"]
assert not forbidden.intersection(by_stream)
geometries = json.loads((dev / "geometries.json").read_text())
chosen = defaultdict(dict)

def mark(row, label):
    chosen[row["stream"]].setdefault(row["id"], dict(row, labels=[]))["labels"].append(label)

matched = set()
for pos in [row for row in rows if row["predicted_exact"]]:
    mark(pos, "dev-exact")
    index = lambda row: int(row["id"].split(":")[2])
    negatives = [row for row in by_stream[pos["stream"]] if not row["predicted_exact"] and row["id"] not in matched]
    neg = min(negatives, key=lambda row: (abs(index(row)-index(pos)), row["id"]))
    mark(neg, "dev-matched")
    matched.add(neg["id"])
for bin_id in sorted({row["bin"] for row in rows}):
    negatives = [row for row in rows if row["bin"] == bin_id and not row["predicted_exact"] and row["id"] not in matched]
    by_margin = sorted(negatives, key=lambda row: (row["erf"]["closest_relative"], row["id"]))
    for row in by_margin[:3]:
        mark(row, "near-guard")
    stable = min(negatives, key=lambda row: (abs(row["natoms"]-([8,10,12,14,16,19][bin_id])), row["id"]))
    mark(stable, "build-control")
    mark(stable, "endpoint-profile")
for row in sorted((row for row in rows if row["predicted_exact"]), key=lambda row:(row["natoms"], row["id"]))[:3]:
    mark(row, "oracle")
tune = "C6H12O/rxn5941"
assert tune in blocks["tune"]
assert tune not in (blocks["measure"] | blocks["extension"])
geometries[tune] = json.loads((r / "inputs/t1x-v3/geometries.json").read_text())[tune]
for index in (1941, 0, 9):
    sid = f"t1x:{tune}:{index}"
    assert sid in geometries[tune]["samples"], (sid, list(geometries[tune]["samples"]))
    chosen[tune][sid] = {"id": sid, "stream": tune, "natoms": len(geometries[tune]["symbols"]), "bin": next(entry["bin"] for entry in manifest["blocks"]["tune"] if entry["stream"] == tune), "predicted_exact": index == 1941,
                         "labels": ["tune-exact" if index == 1941 else "tune-fitted"] + (["endpoint-profile"] if index in (0,9) else [])}
out = {}
for name, samples in chosen.items():
    geometry = geometries[name]
    ids = [geometry["warmup"], *samples]
    out[name] = {"symbols":geometry["symbols"], "warmup":geometry["warmup"],
                 "frames":list(samples.values()), "geometries":{sid:geometry["samples"][sid] for sid in ids}}
with gzip.open(p / "cases.json.gz", "wt") as f:
    json.dump(out,f)
print("confirmed off-block", len(by_stream), "streams, selected GPU", sum(len(v) for v in chosen.values()), "frames")
