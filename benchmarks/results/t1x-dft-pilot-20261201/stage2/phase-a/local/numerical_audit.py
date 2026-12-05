from collections import Counter
from gzip import open as gzopen
import json
from pathlib import Path
import sys

q=Path(sys.argv[1])
data=json.load(gzopen(q/"profiles-summary.json.gz","rt"))
out={"endpoint":{},"fallback":{},"master":{},"guess":{},"route_and_gate_faults":[]}
def rows_stats(rows, key_e, key_f):
    return dict(n=len(rows),energy_max_eh=max((r["abs_dE_eh"] for r in rows),default=None),
                force_max_eh_per_bohr=max((r["max_abs_dF_eh_per_bohr"] for r in rows),default=None),
                energy_cap_eh=key_e,force_cap_eh_per_bohr=key_f,
                excess=[r for r in rows if r["abs_dE_eh"]>key_e or r["max_abs_dF_eh_per_bohr"]>key_f])
for name, rows in data["endpoint_comparison"].items():
    out["endpoint"][name]=rows_stats(rows,5e-9 if "direct" in name else 4e-8,5e-5)
for name, rows in data["fallback"].items():
    if rows:
        if name.endswith(" direct"):
            out["fallback"][name]=dict(n=len(rows), radii="full-range fitted vs full-range exact alongside LR",
                 energy_max_eh=max(r["abs_dE_eh"] for r in rows),force_max_eh_per_bohr=max(r["max_abs_dF_eh_per_bohr"] for r in rows), excess=[])
        else:
            out["fallback"][name]=rows_stats(rows,4e-8,5e-5)
for name, rows in data["master"].items():
    if rows:
        out["master"][name]=rows_stats(rows,1e-10,5e-5)
for name, rows in data["baseline_vs_guess"].items():
    if rows:
        out["guess"][name]=rows_stats(rows,5e-9 if "direct" in name else 4e-8,5e-5)
out["source_worker_faults"]=data["faults"]
out["gpu4pyscf_fock_counters"]={}
for r in data["profiles"]:
    checks=["G2_finite","G3_net_force","G4_net_torque"]
    missing=[x for x in checks if not r.get("gates",{}).get(x,False)]
    if not r.get("converged") or missing:
        out["route_and_gate_faults"].append(dict(mode=r["mode"],level=r["level"],id=r["id"],converged=r.get("converged"),failed_gates=missing))
    if r["mode"].startswith(("g4p","mixed")):
        observed=out["gpu4pyscf_fock_counters"].setdefault(f"L{r['level']} {r['mode']}",Counter())
        observed[f"Its={r['iterations']},builds={r['fock_builds']},force_get_veff={r.get('additional_force_get_veff')}"]+=1
(q/"numerical-audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps({key:{k:[r["n"],r["energy_max_eh"],r["force_max_eh_per_bohr"],len(r["excess"])]
                       for k,r in out[key].items()} for key in ("endpoint","fallback","master","guess")},
                       indent=1))
