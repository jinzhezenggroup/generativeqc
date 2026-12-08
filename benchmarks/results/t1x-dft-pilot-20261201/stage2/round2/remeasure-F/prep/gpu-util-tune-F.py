"""Pooled nvidia-smi utilization (200 ms samples) of the entry-gate tune grids on F, per arm and overall."""
import csv, glob, json, os, statistics, sys, collections
root = sys.argv[1]
out = {}
for step in ("tune-l3", "tune-l5"):
    fs = sorted(glob.glob(f"{root}/gate-{step}-entry-gate-on-F/{step}/*/nvidia-smi.csv"))
    pooled, arms, secs = [], collections.defaultdict(list), collections.Counter()
    for f in fs:
        v = []
        for r in csv.reader(open(f)):
            try: v.append(float(r[3]))
            except Exception: pass
        arm = os.path.basename(os.path.dirname(f)).split("--")[1]
        pooled += v; arms[arm] += v; secs[arm] += 0.2 * len(v)
    out[step] = {"files": len(fs), "hours": round(0.2 * len(pooled) / 3600, 3),
                 "mean_util": round(statistics.mean(pooled), 1),
                 "arms": {a: {"mean_util": round(statistics.mean(v), 1), "hours": round(secs[a] / 3600, 3)} for a, v in sorted(arms.items())}}
print(json.dumps(out, indent=1))
