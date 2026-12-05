"""Render phase-A diagnostics from measured endpoint and trace receipts."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys
q=Path(sys.argv[1])
p=json.load(gzip.open(q/"profiles-summary.json.gz","rt"))
profiles={(r["level"],r["mode"],r["id"]):r for r in p["profiles"]}
def m(rows,key):
    x=[r[key] for r in rows if r.get(key) is not None]
    return mean(x) if x else None
def fmt(x,precision=3):
    return "—" if x is None else f"{x:.{precision}f}"
def divided(a,b):
    return (a/b) if a is not None and b else None
def summ(p,keys):
    return sum(sum(v) for k,v in p.items() if k in keys)
def emax(a,b):
    return abs(a["energy"]-b["energy"])
def fmax(a,b):
    return max(abs(x-y) for f,g in zip(a["forces"],b["forces"],strict=True) for x,y in zip(f,g,strict=True))
def table(headers):
    print("| "+" | ".join(headers)+" |")
    print("| "+" | ".join("---" for _ in headers)+" |")
def row(values):
    print("| "+" | ".join(map(str,values))+" |")
def get(group):
    return [r for l,mode,lab in [group] for (lev,md,_),r in profiles.items()
            if lev==l and md==mode and (not lab or lab in r["labels"])]
def gqcph(data):
    out=[]
    for r in data:
        all_steps=r["native"]["native_fock_frames"]
        f=[o for o in all_steps if (o["fock"] or 0)>1]
        for d in f:
            out.append(dict(J=d["J_ms"],K_full=d.get("K_full_ms",d.get("direct_K_full_ms")),
                            K_lr=d.get("K_lr_ms",d.get("exact_K_lr_ms")),
                            K_full_lr=d["fused_direct_rsh_ms"],xc=d["xc_device_ms"],xc_ao=d["xc_ao_ms"],
                            xc_density=d["xc_density_ms"],xc_points=d["xc_libxc_points_ms"],
                            xc_potential=d["xc_potential_ms"],
                            diis_gram=d["diis_gram_device_ms"],diis_eig_res=(d["other_scf_device_ms"]),
                            host_overhead=d["iteration_completion_minus_device_ms"]+(d["terminal_wall_ms"] or 0),
                            wall=d["wall_ms"]+(d["terminal_wall_ms"] or 0)))
    return out
def g4pph(data):
    out=[]
    for r in data:
        for d in r["g4p"]["fock_frames"]:
            if d["fock"]<=1:
                continue
            p=d["raw_phase_ms"]
            out.append(dict(J=d["J_ms"],K_full=d["K_full_ms"],K_lr=d["K_lr_ms"],
                            K_full_lr=d["K_full_and_lr_ms"],xc=d["xc_wall_ms"],xc_ao=d["xc_ao_ms"],
                            xc_density=d["xc_density_ms"],xc_points=d["xc_libxc_points_ms"],
                            xc_potential=d["xc_potential_and_other_ms"],diis_eig_res=d["diis_solve_ms"],
                            host_overhead=d["unattributed_ms"],wall=d["wall_ms"]))
    return out
labels=[("J","J"),("K full","K_full"),("K LR","K_lr"),("K both, fused","K_full_lr"),
        ("XC inclusive","xc"),("XC AO evaluation","xc_ao"),("XC density","xc_density"),
        ("XC point functional","xc_points"),("XC potential / untimed remainder (G4P)","xc_potential"),
        ("GQC DIIS Gram device only","diis_gram"),("DIIS / eigensolve / residual (GQC)","diis_eig_res"),
        ("Completion / convergence and remaining overhead","host_overhead"),("Full iteration","wall")]
for level in (3,5):
    for panel,gq,g4 in (("Fitted DF","gqc-endpoint","g4p-endpoint"),("Direct","gqc-direct-endpoint","g4p-direct-endpoint")):
        ga=get((level,gq,None)); gb=get((level,g4,None))
        pairs={r["id"] for r in ga}&{r["id"] for r in gb}
        ga=[r for r in ga if r["id"] in pairs]
        gb=[r for r in gb if r["id"] in pairs]
        if not ga or not gb:
            continue
        print(f"\n### L{level} {panel} diagnostics\n")
        table(["Component per build / loop (ms)", "GQC", "G4P", "GQC/G4P"])
        pa,pb=gqcph(ga),g4pph(gb)
        for label,key in labels:
            a,b=m(pa,key),m(pb,key)
            row([label,fmt(a),fmt(b),fmt(divided(a,b))])
        print()
        table(["Frame", "Atoms", "GQC/G4P grid", "GQC iter/build", "G4P cycles/build", "GQC E+F s", "G4P E+F s"])
        for pair in sorted(p["endpoint_comparison"].get(f"L{level} {gq}",[]),key=lambda r:(r["natoms"],r["id"])):
            row([pair["id"],pair["natoms"],f'{pair["left_grid"]}/{pair["right_grid"]}',
                 f'{pair["left_iter"]}/{pair["left_builds"]}',f'{pair["right_iter"]}/{pair["right_builds"]}',
                 fmt(pair["left_s"]),fmt(pair["right_s"])])
        print()
        table(["Setup or force (ms)", "GQC", "G4P", "GQC/G4P"])
        ga=[r["native"] for r in ga]; gb=[r["g4p"] for r in gb]
        for label, a,b in [
            ("Preparation before execute / first-callback setup span",
             mean(sum(t[0] for t in r["native_host"].get("batch_prepare",[])) for r in ga),
             m([{"setup":sum([sum(r["fock_frames"][0]["raw_phase_ms"].get(k,[])) for k in ("grid_setup","guess","ao_setup","setup_full","setup_LR")])}
                for r in gb],"setup")),
            ("Stationary forces, inclusive",m(ga,"force_ms"),m(gb,"force_ms")),
            ("Force J+K full contribution",mean(sum(r["force_term_ms"].get(k,0.) for k in ("J","K_full","J+K_full")) for r in ga),
             mean(summ(r["force_phase_ms"],["J+K_full"]) for r in gb)),
            ("Force K LR contribution",mean(r["force_term_ms"].get("K_lr",0.) for r in ga),
             mean(summ(r["force_phase_ms"],["K_lr"]) for r in gb)),
            ("Force grid XC / remainder",mean(r["force_term_ms"].get("xc_and_other",0.) for r in ga),
             mean(summ(r["force_phase_ms"],["xc"]) for r in gb)),
        ]:
            row([label,fmt(a),fmt(b),fmt(divided(a,b))])

print("\n### L3 fallback work and time\n")
table(["Cohort / engine","n","Mean iter/build", "Untraced E+F s","J ms/build","K full ms/build","K LR ms/build",
       "XC ms/build","DIIS / eig / residual ms/build","Force ms","LR force ms","Metric solve scope ms"])
for lab in ("dev-exact","dev-matched","tune-exact"):
    for mode in ("gqc-trace","g4p-trace"):
        data=get((3,mode,lab))
        if not data: continue
        native=mode.startswith("gqc")
        phases=(gqcph if native else g4pph)(data)
        vols=[r[("native" if native else "g4p")] for r in data]
        lr_force=mean(r["force_term_ms"].get("K_lr",0) for r in vols) if native else mean(summ(r["force_phase_ms"],["K_lr"]) for r in vols)
        metric=mean(sum(r["native_progress_ms"].get("metric_factorization",[])) for r in vols) if native else mean(
            sum(sum(c["raw_phase_ms"].get("metric_setup",[])) for c in r["fock_frames"]) for r in vols)
        row([lab+" / "+mode,len(data),fmt(m(data,"iterations"))+"/"+fmt(m(data,"fock_builds")),
             fmt(mean(r["timing"]["seconds"] for r in data)),
             *[fmt(m(phases,k)) for k in ("J","K_full","K_lr","xc","diis_eig_res")],
             fmt(m(vols,"force_ms")),fmt(lr_force),fmt(metric)])
print()
table(["Comparison group","Pairs","GQC / other E+F s, means","Ratio","Max |ΔE| Eh","Max |ΔF| Eh/Bohr","Over DF E cap / force cap"])
for kind, rows in p["fallback"].items():
    if not rows: continue
    a,b=m(rows,"left_s"),m(rows,"right_s")
    ec=sum(r["abs_dE_eh"]>4e-8 for r in rows)
    fc=sum(r["max_abs_dF_eh_per_bohr"]>5e-5 for r in rows)
    row([kind,len(rows),f"{fmt(a)} / {fmt(b)}",fmt(divided(a,b)),
         f'{max(r["abs_dE_eh"] for r in rows):.5g}',f'{max(r["max_abs_dF_eh_per_bohr"] for r in rows):.5g}',("cross-arm comparison" if kind.endswith(" direct") else f"{ec}/{fc}")])

print("\n### Guess ablations\n")
table(["Condition","n","Mean default → alternative iterations","Mean default → alternative Fock builds","Max |ΔE| Eh","Max |ΔF| Eh/Bohr"])
for kind, rows in p["baseline_vs_guess"].items():
    if not rows:
        continue
    row([kind,len(rows),fmt(m(rows,"left_iter"))+" → "+fmt(m(rows,"right_iter")),
         fmt(m(rows,"left_builds"))+" → "+fmt(m(rows,"right_builds")),
         f'{max(r["abs_dE_eh"] for r in rows):.5g}',f'{max(r["max_abs_dF_eh_per_bohr"] for r in rows):.5g}'])
sad=q/"sad.jsonl.gz"
if sad.exists():
    s={}
    with gzip.open(sad,"rt") as f:
        for line in f:
            r=json.loads(line)
            if "warmup" in r["labels"] or "error" in r:
                continue
            s[r["level"],r["id"],r["seeded"]]=r
    for l in (3,5):
        a=[r for (g,sid,seeded),r in s.items() if g==l and not seeded and (g,sid,True) in s]
        b=[s[l,r["id"],True] for r in a]
        if not a: continue
        row([f"L{l} GQC DF prepared cold → prepared with MINAO-derived seed",len(a),
             fmt(m(a,"iterations"))+" → "+fmt(m(b,"iterations")),
             fmt(m(a,"fock_builds"))+" → "+fmt(m(b,"fock_builds")),
             f'{max(emax(x,y) for x,y in zip(a,b)):.5g}',f'{max(fmax(x,y) for x,y in zip(a,b)):.5g}'])

print("\n## Master comparison\n")
table(["Cohort and builds/route settings","Pairs","Left s","Right s","Left / right","Max |ΔE| Eh","Max |ΔF| Eh/Bohr","Count >1e-10 Eh","Radial route changes"])
for kind,rows in p["master"].items():
    if not rows: continue
    a,b=m(rows,"left_s"),m(rows,"right_s")
    row([kind,len(rows),fmt(a),fmt(b),fmt(divided(a,b)),
         f'{max(r["abs_dE_eh"] for r in rows):.5g}',f'{max(r["max_abs_dF_eh_per_bohr"] for r in rows):.5g}',
         sum(r["abs_dE_eh"]>1e-10 for r in rows),sum(r["left_route"]!=r["right_route"] for r in rows)])
