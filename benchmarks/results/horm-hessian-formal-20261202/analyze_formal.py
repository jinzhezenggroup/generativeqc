"""Analyze the HORM Hessian formal rerun exactly as PROTOCOL.md fixes it.

Usage: python analyze_formal.py <dir> [--json out.json] [--inputs a.npz,b.npz]

<dir> is either the raw task directory (stages/<arm>-r<rep>/records.jsonl and H-*.npy, task-receipt.json) or
this published directory (records.json.xz, task-receipt.json.xz, hessians/*.npy.xz indexed by hessians.json.xz,
samples.json for the formulas). Both give the same analysis.json.
Warm = median over processes of each molecule's warm call (946: second call); range beside it.
Cold = the first call (946) of each process. Failed calls are counted and listed.
The descriptive fields (natoms, nao, formula, work counts, process and construction seconds, SCF convergence, call
counts, runtime flags, raw checks over every GenerativeQC call and the cold 946 Hessian checks) and the missing-call
and unconverged-SCF failure rules were added after the run; they do not change any statistic above.
"""
import hashlib
import io
import json
import lzma
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
ARMS = ("gqc", "g4p193", "g4p190")
REPS = (1, 2, 3)
EVENT = {"gqc": "hessian", "g4p193": "run", "g4p190": "run"}
RAW = (ROOT / "stages").is_dir()
PUBLISHED = None if RAW else json.loads(lzma.decompress((ROOT / "records.json.xz").read_bytes()))["stages"]
ARRAYS = RAW or (ROOT / "hessians").is_dir()
PACK = None if RAW or not ARRAYS else json.loads(lzma.decompress((ROOT / "hessians.json.xz").read_bytes()))["molecules"]
STACKS = {}


def handle(arm, rep, sid, call):
    name = f"H-{sid}-call{call}.npy"
    return ROOT / "stages" / f"{arm}-r{rep}" / name if RAW else (sid, f"{arm}-r{rep}", name)


def load(h):
    if RAW:
        return np.load(h)
    sid, stage, name = h
    if sid not in STACKS:  # verify the packed file, then keep its (k, 3N, 3N) stack
        packed = (ROOT / PACK[sid]["file"]).read_bytes()
        if hashlib.sha256(packed).hexdigest() != PACK[sid]["xz_sha256"]:
            raise ValueError(f"{PACK[sid]['file']} differs from hessians.json.xz")
        STACKS[sid] = np.load(io.BytesIO(lzma.decompress(packed)), allow_pickle=False)
    rows = PACK[sid]["rows"]
    return STACKS[sid][next(i for i, r in enumerate(rows) if r["stage"] == stage and r["file"] == name)]


def arg(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def stage_records(arm, rep):
    if RAW:
        path = ROOT / "stages" / f"{arm}-r{rep}" / "records.jsonl"
        return list(map(json.loads, path.read_text().splitlines())) if path.exists() else None
    return PUBLISHED.get(f"{arm}-r{rep}")


def rows(arm, rep):
    rs = stage_records(arm, rep)
    return None if rs is None else [r for r in rs if r.get("event") == EVENT[arm]]


EXPECTED = ("946,946,36160,13661,15585,12819,17773,13400,36298,24151,6836,14529,37370,29472,47464,10055,6482"
            .split(","))  # PROTOCOL.md: the ordered calls of every process
WORK = ("completed_directions", "induced_fock_actions", "exact_primitive_components",
        "one_electron_primitive_components", "grid_right_directions", "grid_mixed_contractions", "response_iterations",
        "cpks_physical_checks", "cpks_cached_actions", "cpks_proposal_iterations", "cpks_strict_iterations")
FLAGS = ("derivative_authority", "runtime_compilation", "numerical_host_fallbacks", "displaced_scf_evaluations",
         "posthoc_symmetrization", "intermediate_panel_downloads", "execution_residency", "response_algorithm")

data, failures, cold, H, ids = {}, [], {}, {}, []
natoms, nao, converged, calls, construct = {}, {}, {}, [0, 0], []
ngrids, work, flags, every_call, H0 = {}, {}, {}, {"asym_max": 0.0, "translation_max": 0.0, "calls": 0}, {}
for arm in ARMS:
    for rep in REPS:
        rs = rows(arm, rep)
        if rs is None:
            failures.append(f"{arm}-r{rep}: no records")
            continue
        seen = {(r["call_index"], r["id"]) for r in rs}
        failures += [f"{arm}-r{rep} {sid} call{k}: no record" for k, sid in enumerate(EXPECTED) if (k, sid) not in seen]
        construct += [r["seconds"] for r in stage_records(arm, rep) if r.get("event") == "construct"]
        for r in rs:
            calls[1] += 1
            if r.get("status") != "ok" or r.get("converged") is False:  # an unconverged SCF counts as failed
                why = r.get("error", "") if r.get("status") != "ok" else "SCF not converged"
                failures.append(f"{arm}-r{rep} {r['id']} call{r['call_index']}: {why[:160]}")
                continue
            calls[0] += 1
            natoms.setdefault(r["id"], set()).add(r["natoms"])
            if "nao" in r:
                nao.setdefault(r["id"], set()).add(r["nao"])
            if "ngrids" in r:
                ngrids.setdefault(r["id"], set()).add(r["ngrids"])
            if "converged" in r:
                converged.setdefault(arm, []).append(bool(r["converged"]))
            if arm == "gqc":  # the driver's raw checks cover every call, the cold one included
                every_call["asym_max"] = max(every_call["asym_max"], r["asym_max"])
                every_call["translation_max"] = max(every_call["translation_max"], r["translation_max"])
                every_call["calls"] += 1
                dg = r.get("diagnostics", {})
                if r["call_index"] > 0:
                    for key in WORK:
                        work.setdefault(r["id"], {}).setdefault(key, set()).add(dg.get(key))
                for key in FLAGS:
                    flags.setdefault(key, set()).add(json.dumps(dg.get(key)))
            if r["call_index"] == 0:
                cold.setdefault(arm, []).append(r["seconds"])
                if ARRAYS:
                    H0[(arm, rep)] = handle(arm, rep, r["id"], 0)
                continue  # the first 946 call is the cold sample, never warm
            data.setdefault(arm, {}).setdefault(r["id"], []).append(r["seconds"])
            if r["id"] not in ids:
                ids.append(r["id"])
            if ARRAYS:
                H[(arm, rep, r["id"])] = handle(arm, rep, r["id"], r["call_index"])

formula = {}
if arg("--inputs"):
    for p in arg("--inputs").split(","):
        d = np.load(p)
        for k in d.files:
            sid, field = k.split("/")
            if field == "charges" and sid in ids:
                counts = {}
                for z in d[k].astype(int).ravel():
                    sym = {1: "H", 6: "C", 7: "N", 8: "O"}[int(z)]
                    counts[sym] = counts.get(sym, 0) + 1
                order = [s for s in ("C", "H") if s in counts] + sorted(s for s in counts if s not in ("C", "H"))
                formula[sid] = "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)
elif (ROOT / "samples.json").exists():  # the published directory carries the formulas, not the coordinates
    formula = {s["id"]: s["formula"] for s in json.loads((ROOT / "samples.json").read_text())["samples"]}

out = {"molecules": {}, "cold": {a: cold.get(a, []) for a in ARMS}, "failures": failures}
print(f"{'id':>6} {'GQC warm (range)':>22} {'G4P1.9.3':>20} {'G4P1.9.0':>20} {'r193':>5} {'r190':>5} "
      f"{'dH193':>8} {'dH190':>8} {'asym':>8} {'transl':>8} {'gqc rep':>8}")
for sid in ids:
    m = {}
    for arm in ARMS:
        t = data.get(arm, {}).get(sid, [])
        m[arm] = {"n": len(t), "median": statistics.median(t) if t else None, "min": min(t) if t else None,
                  "max": max(t) if t else None}
    g = [load(H[k]) for k in sorted(H) if k[0] == "gqc" and k[2] == sid]
    ref = {arm: [load(H[k]) for k in sorted(H) if k[0] == arm and k[2] == sid] for arm in ("g4p193", "g4p190")}
    acc = {}
    if g:
        n = g[0].shape[0] // 3
        acc["asym"] = max(float(np.abs(h - h.T).max()) for h in g)
        acc["transl"] = max(float(np.abs(h.reshape(n, 3, n, 3).sum(axis=2)).max()) for h in g)
        acc["gqc_rep"] = max(float(np.abs(h - g[0]).max()) for h in g)
        for arm, hs in ref.items():
            if hs:
                acc[f"dH_{arm}"] = max(float(np.abs(h - r).max()) for h in g for r in hs)
                acc[f"{arm}_rep"] = max(float(np.abs(r - hs[0]).max()) for r in hs)
    if ref["g4p193"] and ref["g4p190"]:
        acc["g4p193_vs_190"] = max(float(np.abs(a - b).max()) for a in ref["g4p193"] for b in ref["g4p190"])
    ratio = {arm: (m["gqc"]["median"] / m[arm]["median"]) if m["gqc"]["median"] and m[arm]["median"] else None
             for arm in ("g4p193", "g4p190")}
    out["molecules"][sid] = {"times": m, "ratio": ratio, "accuracy": acc}
    one = lambda s: next(iter(s)) if s and len(s) == 1 else sorted(s) if s else None
    out["molecules"][sid].update(natoms=one(natoms.get(sid)), nao=one(nao.get(sid)), formula=formula.get(sid))
    out["molecules"][sid]["work"] = {"g4p_ngrids": one(ngrids.get(sid)),
                                     "gqc": {k: one(v) for k, v in work.get(sid, {}).items()}}
    fmt = lambda x: f"{x['median']:6.2f} ({x['min']:.2f}-{x['max']:.2f})" if x["median"] else "   n/a"
    f = lambda v, s=".1e": format(v, s) if isinstance(v, float) else "n/a"
    print(f"{sid:>6} {fmt(m['gqc']):>22} {fmt(m['g4p193']):>20} {fmt(m['g4p190']):>20} "
          f"{f(ratio['g4p193'], '.2f'):>5} {f(ratio['g4p190'], '.2f'):>5} {f(acc.get('dH_g4p193')):>8} "
          f"{f(acc.get('dH_g4p190')):>8} {f(acc.get('asym')):>8} {f(acc.get('transl')):>8} {f(acc.get('gqc_rep')):>8}")

for arm in ("g4p193", "g4p190"):
    rs = [v["ratio"][arm] for v in out["molecules"].values() if v["ratio"][arm]]
    if rs:
        print(f"ratio GQC/{arm}: {min(rs):.2f}-{max(rs):.2f}, below 1 on {sum(r < 1 for r in rs)}/{len(rs)}")
        out[f"ratio_range_{arm}"] = [min(rs), max(rs)]
for arm in ARMS:
    print(f"cold 946 {arm}: {[round(x, 2) for x in cold.get(arm, [])]}")
g193 = [v["accuracy"].get("g4p193_vs_190") for v in out["molecules"].values() if v["accuracy"].get("g4p193_vs_190") is not None]
if g193:
    print(f"G4P 1.9.3 vs 1.9.0 max|dH| {max(g193):.1e}")
if not ARRAYS:
    print("accuracy: skipped, no Hessian arrays in this directory")
print("failures:", failures or "none")

rp = ROOT / "task-receipt.json"
receipt = json.loads(rp.read_bytes() if rp.exists() else lzma.decompress((ROOT / "task-receipt.json.xz").read_bytes()))
stage_s = {s["name"]: s["seconds"] for s in receipt["stages"]}
out["process_seconds"] = {a: [stage_s.get(f"{a}-r{rep}") for rep in REPS] for a in ARMS}
out["construct_seconds_gqc"] = construct
out["scf_converged"] = {a: [sum(v), len(v)] for a, v in converged.items()}
out["calls"] = {"ok": calls[0], "total": calls[1]}
out["gqc_every_call"] = every_call
out["gqc_flags"] = {k: sorted(json.loads(x) for x in v) if len(v) > 1 else json.loads(next(iter(v)))
                    for k, v in flags.items()}
if ARRAYS and H0:  # cold 946 Hessians: raw checks, repeat against the warm call, and difference to GPU4PySCF
    c = {}
    for (arm, rep), p in sorted(H0.items()):
        if arm != "gqc":
            continue
        h, w = load(p), load(H[("gqc", rep, "946")])
        n = h.shape[0] // 3
        c["asym"] = max(c.get("asym", 0.0), float(np.abs(h - h.T).max()))
        c["transl"] = max(c.get("transl", 0.0), float(np.abs(h.reshape(n, 3, n, 3).sum(axis=2)).max()))
        c["cold_vs_warm"] = max(c.get("cold_vs_warm", 0.0), float(np.abs(h - w).max()))
        for g in ("g4p193", "g4p190"):
            refs = [load(q) for (a2, _), q in H0.items() if a2 == g]
            refs += [load(H[k]) for k in H if k[0] == g and k[2] == "946"]
            c[f"dH_{g}"] = max([c.get(f"dH_{g}", 0.0)] + [float(np.abs(h - r).max()) for r in refs])
    out["gqc_cold_946"] = c
print("process seconds:", {a: [round(x, 1) for x in v if x] for a, v in out["process_seconds"].items()})
print("GQC raw checks over every call:", every_call, "cold 946:", out.get("gqc_cold_946", "needs the arrays"))
if arg("--json"):  # one line per molecule and per top-level field, to stay within the evidence budget
    c = lambda v: json.dumps(v, separators=(",", ":"))
    mols = ",\n".join(f" {c(k)}:{c(v)}" for k, v in out["molecules"].items())
    rest = "".join(f',\n{c(k)}:{c(v)}' for k, v in out.items() if k != "molecules")
    Path(arg("--json")).write_text('{"molecules":{\n' + mols + "\n}" + rest + "\n}\n")
