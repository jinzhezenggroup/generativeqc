from collections import defaultdict
from gzip import open as gzopen
from hashlib import file_digest
import json
from pathlib import Path
import sys
root, target = map(Path, sys.argv[1:])

def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def regions(op):
    sums = {}
    for row in op["regions"]:
        name = row["name"]
        tally = sums.setdefault(name,[0,0.,0.])
        tally[0] += 1
        tally[1] += (row.get("host_ms") or 0)
        tally[2] += (row.get("gpu_ms") or 0)
    return sums

def pack(op):
    return [op["id"], op["host_completion_ms"], op.get("gpu_ms"), regions(op), op["counters"]]

with gzopen(target, "wt") as f:
    for trace in sorted(root.glob("*--*/trace-*.jsonl")):
        progress = trace.with_name(trace.name.replace("trace-", "progress-"))
        host = trace.with_name(trace.name.replace("trace-", "host-"))
        stage, mode, level = trace.parent.name.split("--")
        frames = read(trace.parent/"results.jsonl")
        index = trace.stem.split("-",1)[1]
        frame = next(r for r in frames if r["role"]=="production" and r["id"].split(":")[2]==index)
        events = read(trace)
        ops = defaultdict(list)
        for op in events:
            ops[op["operation"]].append(pack(op))
        prog = defaultdict(list)
        for record in (read(progress) if progress.is_file() else []):
            if record["event"] == "END":
                prog[record["name"]].append(record["elapsed_ms"])
        host_timing = defaultdict(list)
        if host.is_file():
            for parent in read(host):
                for row in parent["regions"]:
                    host_timing[row["name"]].append([row["wall_ms"],row["cpu_ms"],row["reason"]])
        hashes = {}
        for source in (trace,progress,host):
            if not source.is_file():
                continue
            with source.open("rb") as handle:
                hashes[source.name] = file_digest(handle,"sha256").hexdigest()
        f.write(json.dumps({"id":frame["id"],"mode":mode,"level":int(level[1:]),"hashes":hashes,
                            "bad_trace":[[r["id"],r["operation"],r["valid"],r["dropped_regions"]]
                                         for r in events if not r["valid"] or r["dropped_regions"]],
                            "operations":ops,"progress":prog,"host":host_timing},separators=(",",":"))+"\n")
