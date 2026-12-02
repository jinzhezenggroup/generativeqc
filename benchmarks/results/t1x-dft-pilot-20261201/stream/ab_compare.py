"""Compare matched A/B/C arms of the #3461 run (tune/ab3461) per level, J/K, property and molecule.

Reads <run>/l{L}-{arm}{rep}/<stream>--<engine-arm>/records.jsonl.  For each cell it reports the median
production seconds per structure over both repetitions (3 structures x 2 reps), the steady-phase
seconds sum per repetition, SCF iterations, provisional/target nonlocal Focks, peak device memory, and
the max |dE| / max |dF| of each candidate against arm A on the same structure ids.  Every production
record must have passed its gates; a missing or failed record is reported, never dropped silently.
"""

import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
arms = [line.split(":")[0] for line in (run / "arms.txt").read_text().split()]
streams = ["C2H2N4__rxn0834", "C4H6O2__rxn4050", "C5H10O2__rxn5719", "C6H12O__rxn5941"]
engine_arms = ["gqc-df-energy", "gqc-direct-energy", "gqc-df", "gqc-direct"]
problems = []


def load(level, arm, rep, stream, engine_arm):
    base = run / f"l{level}-{arm}{rep}" / f"{stream}--{engine_arm}"
    records = [json.loads(x) for x in (base / "records.jsonl").read_text().splitlines() if x.strip()]
    summary = json.loads((base / "summary.json").read_text())
    production = [r for r in records if r["role"] == "production"]
    for r in production:
        if not r.get("passed") or r.get("status") != "returned":
            problems.append(f"l{level} {arm}{rep} {stream} {engine_arm} {r['id']} status={r.get('status')} passed={r.get('passed')}")
    return production, summary


def short(stream):
    return stream.split("__")[0]


out = {}
for level in (5, 3):
    print(f"\n## Treutler level {level} (VV10 level 3)\n")
    header = "| arm | " + " | ".join(f"{short(s)}" for s in streams) + " |"
    for engine_arm in engine_arms:
        print(f"\n### {engine_arm}: median s/structure (6 = 3 structures x 2 reps); iterations; prov/target Focks; peak MiB\n")
        print(header)
        print("| --- |" + " --- |" * len(streams))
        ref = {}
        for arm in arms:
            cells = []
            for stream in streams:
                seconds, iters, prov, targ, mem, steady = [], set(), set(), set(), [], []
                by_id = {}
                for rep in (1, 2):
                    production, summary = load(level, arm, rep, stream, engine_arm)
                    for r in production:
                        seconds.append(r["seconds"])
                        iters.add(r["iterations"])
                        nw = r.get("nonlocal_work") or {}
                        prov.add(nw.get("provisional_focks"))
                        targ.add(nw.get("target_focks"))
                        by_id.setdefault(r["id"], []).append(r)
                    mem.append(summary.get("peak_device_memory_mib_nvidia_smi"))
                    steady.append(summary.get("steady_phase_seconds"))
                med = statistics.median(seconds)
                key = (level, engine_arm, stream)
                if arm == arms[0]:
                    ref[stream] = by_id
                    delta = ""
                else:
                    de, df = 0.0, 0.0
                    for sid, recs in by_id.items():
                        a = ref[stream][sid][0]
                        for r in recs:
                            de = max(de, abs(r["energy"] - a["energy"]))
                            if r.get("forces_eh_per_bohr") and a.get("forces_eh_per_bohr"):
                                for fr, fa in zip(r["forces_eh_per_bohr"], a["forces_eh_per_bohr"]):
                                    df = max(df, max(abs(x - y) for x, y in zip(fr, fa)))
                    delta = f" dE {de:.0e}" + (f" dF {df:.0e}" if "energy" not in engine_arm else "")
                out.setdefault(key, {})[arm] = {"median_seconds": med, "seconds": seconds, "iterations": sorted(iters),
                                                 "provisional_focks": sorted(prov), "target_focks": sorted(targ),
                                                 "peak_mib": mem, "steady_phase_seconds": steady}
                ratio = "" if arm == arms[0] else f" ({med / out[key][arms[0]]['median_seconds']:.2f}x)"
                it = "/".join(map(str, sorted(iters)))
                pv = "/".join(map(str, sorted(prov))) + ";" + "/".join(map(str, sorted(targ)))
                cells.append(f"{med:.2f}{ratio}; it {it}; F {pv}; {max(m for m in mem if m is not None)}{delta}")
            print(f"| {arm} | " + " | ".join(cells) + " |")
print("\nproblems:", problems if problems else "none")
(run / "ab_compare.json").write_text(json.dumps({f"l{k[0]}|{k[1]}|{k[2]}": v for k, v in out.items()}, indent=1))
