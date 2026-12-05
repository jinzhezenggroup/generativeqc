"""Reduce only stage-2 diagnostic files. Native wall and CUDA events stay distinct."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import sys

q = Path(sys.argv[1])
def read(name):
    path = q / name
    if not path.exists():
        return []
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]

def sum_phase(phases, names):
    return sum(sum(vals) for name, vals in phases.items() if name in names)

def estimate(rows, fields):
    return {name:mean(v) for name in fields
            if (v := [r[name] for r in rows if r.get(name) is not None])}

def max_error(a,b):
    return {"id":a["id"], "abs_dE_eh":abs(a["energy"]-b["energy"]),
            "max_abs_dF_eh_per_bohr":max(abs(x-y) for f,g in zip(a["forces"],b["forces"],strict=True)
                          for x,y in zip(f,g,strict=True))}

def ntime(row, phase):
    return sum(r[1] for r in row["operations"].get(phase,[]))

def timed_subset(row, phases):
    return [piece for phase in phases for piece in row["operations"].get(phase,[])]

def native_frame(raw, native):
    ops = native["operations"]
    frames = []
    for row in ops.get("ks_iteration",[]):
        fock = row[4].get("fock_build")
        nxt = next((r[0] for r in ops["ks_iteration"] if r[0]>row[0]),math.inf)
        finish = next((r for r in ops.get("ks_finish",[]) if row[0]<r[0]<nxt),None)
        def children(names):
            return [r for name in names for r in ops.get(name,[]) if row[0]<r[0]<nxt]
        def rn(names, which):
            return sum(v[which] for k,v in row[3].items() if k in names)
        def xcomponents(names):
            return sum(v[2] for xc in children(["cuda_ks_xc_shared"]) for k,v in xc[3].items() if k in names)
        def ath(name):
            return sum(r[1] for r in children(name))
        def dev_time(rows, key):
            return sum(row[3].get(key,[0,0,0])[2] for row in rows)
        out = {
            "fock":fock,"wall_ms":row[1],
            "J_ms":ath(["ri_j","direct_j"]),"fit_K_total_ms":ath(["ri_k","ri_k_occupied"]),
            "exact_K_lr_ms":ath(["cuda_lr_eri_action"]),"exact_full_eri_ms":ath(["cuda_full_eri_action"]),
            "fused_direct_rsh_ms":ath(["cuda_direct_rsh_eri_action","direct_rsh_fock_resident"]),
            "direct_K_full_ms":ath(["direct_k"]),
            "ortho_diis_gram_ms":ath(["structured_gram"]),
            "jk_device_ms":rn(["ks_jk"],2),"xc_device_ms":rn(["ks_xc"],2),
            "xc_ao_ms":xcomponents(["xc_ao"]),
            "xc_density_ms":xcomponents(["xc_density_features","xc_occupied_projection","xc_matrix_projection","xc_compact_density"]),
            "xc_libxc_points_ms":xcomponents(["xc_points"]),
            "xc_potential_ms":xcomponents(["xc_potential","xc_compact_potential"]),
            "unattributed_ms":row[1]-rn(["ks_jk","ks_xc"],2),
            "terminal_wall_ms":finish[1] if finish else None,
        }
        radial = sorted(children(["ri_k", "ri_k_occupied"]),key=lambda x:x[0])
        jk_ms, xc_ms = rn(["ks_jk"],2), rn(["ks_xc"],2)
        out["other_scf_device_ms"] = rn(["ks_iteration"],2) - jk_ms - xc_ms
        out["iteration_completion_minus_device_ms"] = row[1] - rn(["ks_iteration"],2)
        out["diis_gram_device_ms"] = dev_time(children(["structured_gram"]),"structured_gram")
        if raw["route"] == "fitted" and len(radial) == 2:
            out.update(K_full_ms=radial[0][1], K_lr_ms=radial[1][1])
        elif raw["route"] == "exact" and len(radial) == 1:
            out.update(K_full_ms=radial[0][1])
        ck = children(["cuda_lr_eri_action"])
        out["K_lr_bucket_device_ms"] = {label:sum(region[2] for r in ck for name,region in r[3].items() if name.startswith(label))
                                       for label in ("lr_direct_recompute/", "lr_gpu_replay/", "lr_host_replay/", "lr_disk_replay/")}
        frames.append(out)
    force = sorted(ops.get("force_response",[]),key=lambda r:r[0])
    force_terms = {}
    exact_ms = ntime(native,"direct_rsh_force_resident")
    if raw["mode"].startswith(("gqc-direct", "direct")):
        force_terms = {"J+K_full":ntime(native,"direct_jk_force_resident"),"K_lr":exact_ms}
    elif len(force) == 3:
        force_terms = dict(K_full=force[0][1], J=force[1][1], K_lr=force[2][1])
    elif len(force) == 2 and raw["route"] == "exact":
        force_terms = dict(K_full=force[0][1], J=force[1][1], K_lr=exact_ms)
    force_terms["one_electron"] = ntime(native,"one_electron_stationary_pair") + ntime(native,"one_electron_stationary_pair_resident")
    force_terms["xc_and_other"] = ntime(native,"stationary_force")-sum(force_terms.values())
    return {"native_fock_frames":frames,"force_term_ms":force_terms, "xc_facts":[r[4] for r in ops.get("cuda_ks_xc_shared",[])[:1]], "native_bad_trace":native["bad_trace"],
            "native_op_count":{k:len(v) for k,v in ops.items()}, "force_ms":ntime(native,"stationary_force"),
            "exact_lr_force_ms":ntime(native,"direct_rsh_force_resident"),
            "native_force_components_ms":[r[3] for r in native["operations"].get("stationary_force",[])],
            "native_progress_ms":native["progress"], "native_host":native.get("host",{}), "trace_sha256":native["hashes"]}

def g4p_frame(raw):
    trace = raw["traced"]
    frames = []
    for c in trace["cycle_profile"]:
        p = c["phases"]
        j, k = sum_phase(p,["J"]), sum_phase(p,["K_full"])
        if not j and "J+K_full" in p:
            j = sum_phase(p,["J_contractions"])
            k = sum_phase(p,["J+K_full"])-j
        xc, diis = sum_phase(p,["xc"]), sum_phase(p,["DIIS+Fock","diagonalization"])
        lr, combined = sum_phase(p,["K_lr"]), sum_phase(p,["K_full+K_lr"])
        ao, density, libxc = sum_phase(p,["xc_ao"]),sum_phase(p,["xc_density"]),sum_phase(p,["xc_libxc"])
        frames.append(dict(fock=c["cycle"],wall_ms=c["wall_ms"],J_ms=j,K_full_ms=k,K_lr_ms=lr,
                           K_full_and_lr_ms=combined,xc_wall_ms=xc,xc_ao_ms=ao,xc_density_ms=density,
                           xc_libxc_points_ms=libxc,xc_potential_and_other_ms=xc-ao-density-libxc,
                           diis_solve_ms=diis,unattributed_ms=c["wall_ms"]-j-k-lr-combined-xc-diis,
                           raw_phase_ms=p))
    return {"fock_frames":frames, "force_ms":trace["force_ms"],"force_phase_ms":trace["force_profile"],
            "scf_ms":trace["scf_ms"],"post_cycle":trace["post_cycle"],
            "metric_kinds":trace["metric_kinds"],"metric_cutoff":trace["metric_cutoff"]}

profiles = {}
build_pairs = []
faults = []
for phase in ("endpoint","endpoint-recover2","fallback","master-pair","coarse"):
    rows = read(phase+".jsonl.gz")
    native = {(r["id"],r["level"],r["mode"]):r for r in read(phase+"-native.jsonl.gz")}
    for row in rows:
        if row["role"] != "production":
            continue
        if "unsupported" in row:
            faults.append({key:row.get(key) for key in ("mode","level","id","unsupported_type","unsupported")})
            continue
        if "error" in row:
            faults.append({key:row.get(key) for key in ("mode","level","id","error_type","error")})
            continue
        key = (row["id"],row["level"],row["mode"])
        profiles[key] = row
        if key in native:
            row["native"] = native_frame(row,native[key])
            prof_count = len(row["native"]["native_fock_frames"])
            if row.get("fock_builds") is None and prof_count:
                row["fock_builds"] = prof_count
                row["fock_builds_source"] = "native traced physical iterations in same-geometry rerun"
        if "traced" in row and row["mode"].startswith("g4p"):
            row["g4p"] = g4p_frame(row)

def pair(level,left,right,required=None):
    pairs = [(r, profiles[(sid,l,right)]) for (sid,l,a),r in profiles.items()
             if l==level and a==left and (sid,l,right) in profiles and (required is None or required in r["labels"])]
    res = []
    for a,b in pairs:
        err = max_error(a,b)
        res.append({**err, "natoms":a.get("natoms"),"bin":a.get("bin"),"left_s":a["timing"]["seconds"],
                    "right_s":b["timing"]["seconds"],"left_iter":a["iterations"],"right_iter":b["iterations"],
                    "left_builds":a.get("fock_builds"),"right_builds":b.get("fock_builds"),
                    "left_grid":a.get("grid_points"), "right_grid":b.get("grid_points"),
                    "left_route":a.get("route"),"right_route":b.get("route"),
                    "left_guess":a.get("initial_guess"),"right_guess":b.get("initial_guess"),
                    "left_gates":a.get("gates"),"right_gates":b.get("gates")})
    return res

out = {"baseline_vs_guess":{},"endpoint_comparison":{},"fallback":{},"master":{},"faults":faults,
       "profiles":[r for r in profiles.values()]}
for level in (3,5):
    for mode in ("gqc-endpoint","gqc-direct-endpoint","g4p-endpoint","g4p-direct-endpoint"):
        diff = pair(level,mode,mode+("-minao" if mode.startswith("gqc") else "-huckel"))
        out["baseline_vs_guess"][f"L{level} {mode}"] = diff
    for a,b in (("gqc-endpoint","g4p-endpoint"),("gqc-direct-endpoint","g4p-direct-endpoint")):
        out["endpoint_comparison"][f"L{level} {a}"] = pair(level,a,b)
for label in ("dev-exact","dev-matched","tune-exact","tune-fitted"):
    for a,b in (("gqc-trace","g4p-trace"),("g4p-trace","direct"),("g4p-trace","mixed"),("gqc-trace","mixed")):
        out["fallback"][f"{label} {a} {b}"] = pair(3,a,b,label)
for label in ("dev-exact","build-control","tune-exact","tune-fitted"):
    for mode in ("df","direct"):
        a,b = mode,mode+"-latest"
        base_pairs = pair(3,a,b,label)
        if label in ("dev-exact","tune-exact") and mode=="df":
            paired = {row["id"] for row in base_pairs}
            borrowed = [dict(row,base_phase="same-node fallback endpoint")
                        for row in pair(3,"gqc-trace",b,label) if row["id"] not in paired]
            base_pairs += borrowed
        out["master"][f"{label} {a} {b}"] = base_pairs
        output = pair(3,b,b+"-legacy",label)
        if output:
            out["master"][f"{label} {b} {b}-legacy"] = output
for mode in ("df","direct"):
    for label in ("build-control","tune-fitted","tune-exact"):
        out["master"][f"L5 {label} {mode} {mode}-latest"] = pair(5,mode,mode+"-latest",label)

with gzip.open(q/"profiles-summary.json.gz","wt") as f:
    json.dump(out,f,separators=(",",":"))
print({k:{l:len(rows) for l,rows in v.items()} for k,v in out.items() if isinstance(v,dict)})
