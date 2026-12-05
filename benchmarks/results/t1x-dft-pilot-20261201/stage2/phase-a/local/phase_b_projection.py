"""Tune time budgets and explicitly hypothetical stage-2 PR effects."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys

q=Path(sys.argv[1])
out=json.load(gzip.open(q/"profiles-summary.json.gz","rt"))
data={(r["level"],r["mode"],r["id"]):r for r in out["profiles"]}
old={float(row["level"]):row for row in map(json.loads,(q/"tune-exact-time.jsonl").read_text().splitlines())}
cases=json.loads((q/"endpoint-cases.json").read_text())
fit_control=[r for r in cases if "build-control" in r["labels"]]
dev=json.loads((q/"predictor-summary.json").read_text())
fallback_row=json.loads((q/"candidate-budget.json").read_text()).get("fallback_diagnostic_sensitivity")
metrics=json.loads((q/"fallback-phases.json").read_text())
sad={}
if (q/"sad.jsonl.gz").exists():
    for r in map(json.loads,gzip.open(q/"sad.jsonl.gz","rt")):
        if "error" not in r and "warmup" not in r["labels"]:
            sad[(r["level"],r["id"],r["seeded"])]=r
assumption={"ao_repeated_fraction_saved":.75,"potential_fraction_saved":.25,
            "whitening_materialization_fraction_saved":.25,
            "exact_lr_fraction_saved":.5,"direct_lr_fraction_saved":.25,
            "fallback_materialization_credit":.10,
            "fitted_lr_force_fraction_saved":.33,
            "direct_j_fraction_saved":.25}
def t(row):
    return row["timing"]["seconds"]
def trace_scale(row):
    return min(1,t(row)/t(row["traced"])) if "traced" in row else 1.
def phases(row):
    return row["native"]["native_fock_frames"]
def total(row,field,skip_first=False):
    return sum((r.get(field) or 0) for r in phases(row)[int(skip_first):])/1000.
def profile_for(level,arm,sid):
    for name in (("gqc-direct-coarse-endpoint" if arm=="direct" else "gqc-coarse-endpoint"),
                 (f"{arm}-latest-endpoint" if arm=="direct" else "df-latest-endpoint"),
                 ("gqc-direct-endpoint" if arm=="direct" else "gqc-endpoint")):
        row=data.get((level,name,sid))
        if row and "native" in row: return row
    raise LookupError((level,arm,sid))
def by_control(level,arm):
    d={}
    for case in fit_control:
        sid,b=case["id"],case["bin"]
        r=profile_for(level,arm,sid)
        historical=data[level,("gqc-direct-endpoint" if arm=="direct" else "gqc-endpoint"),sid]
        scale=trace_scale(r)
        npanel=len(phases(r))
        xcs=scale*(assumption["ao_repeated_fraction_saved"]*total(r,"xc_ao_ms",True)
                  +assumption["potential_fraction_saved"]*total(r,"xc_potential_ms"))
        pri=r["native"]["native_progress_ms"].get("resident_three_center_materialization")
        if pri is None:
            pri=historical["native"]["native_progress_ms"].get("resident_three_center_materialization", [])
        setup=(assumption["whitening_materialization_fraction_saved"]*sum(pri)/1000.*scale if arm=="df" else 0.)
        d_lr=0.
        if arm=="direct":
            lr_cost=total(r,"exact_K_lr_ms")
            if lr_cost:
                d_lr=(lr_cost+r["native"]["exact_lr_force_ms"]/1000.)*scale*assumption["direct_lr_fraction_saved"]
        m=data.get((level,arm+"-latest",sid))
        before=data.get((level,arm,sid))
        repeats=[(data[(level,f"{arm}-rerun-{rep}",sid)],data[(level,f"{arm}-latest-rerun-{rep}",sid)])
                 for rep in (1,2,3) if (level,f"{arm}-rerun-{rep}",sid) in data and
                                       (level,f"{arm}-latest-rerun-{rep}",sid) in data]
        observed_master_delta=median(t(a)-t(b) for a,b in repeats) if repeats else (t(before)-t(m) if before and m else 0.)
        guess=0.
        if arm=="direct":
            alt=data.get((level,"gqc-direct-endpoint-minao",sid))
            if alt:
                saved=historical["fock_builds"]-alt["fock_builds"]
                gp=lambda rr:(rr.get("initial_guess") or {}).get("preparation_seconds",0.)
                guess=scale*saved*total(r,"wall_ms")/max(1,npanel)+gp(historical)-gp(alt)
        else:
            a,b1=sad.get((level,sid,False)),sad.get((level,sid,True))
            if a and b1:
                guess=scale*(a["fock_builds"]-b1["fock_builds"])*total(r,"wall_ms")/max(1,npanel)
        fit_force=(historical["native"]["force_term_ms"].get("K_lr",0.)/1000.
                   *assumption["fitted_lr_force_fraction_saved"] if arm=="df" else 0.)
        direct_j=(scale*total(r,"J_ms")*assumption["direct_j_fraction_saved"]
                  if arm=="direct" else 0.)
        d[b]={"xc":xcs,"setup":setup,"fit_force":fit_force,"direct_j":direct_j,"master":0., "observed_master_delta_seconds":observed_master_delta,
              "direct_lr":d_lr,"guess":guess,
              "guess_measured":arm=="direct" or (level,sid,True) in sad,
              "scale":scale,"profile":r["mode"]}
    return d

predictions=[]
for level in (3,5):
    tune_est=json.loads((q/f"tune-l{level}-estimate.json").read_text())
    w=tune_est["bin_weights"]
    tune_analysis=json.loads((q/f"tune-l{level}-analysis.json").read_text())
    for arm in ("df","direct"):
        rates=[]
        ref=tune_est["arms"]["gpu4pyscf-"+arm]["seconds_per_attempted_label"]
        base=tune_est["arms"]["gqc-"+arm]["seconds_per_attempted_label"]
        c=by_control(level,arm)
        delta={key:sum(w[b]*r[key] for b,r in c.items()) for key in ("master","xc","setup","fit_force","direct_j","guess","direct_lr")}
        exact_share=w[5]/tune_est["streams_per_bin"][5]/tune_analysis["arms"]["gqc-df"]["per_stream"]["C6H12O/rxn5941"]["steady_attempts"]
        # Exact LR chunks are grid-independent at a fixed D; the L5 estimate borrows
        # the L3 isolated cost, and uses the L5 original endpoint denominator.
        repair_l3=data.get((3,"gqc-trace","t1x:C6H12O/rxn5941:1941"))
        exact_delta=(total(repair_l3,"exact_K_lr_ms")+repair_l3["native"]["exact_lr_force_ms"]/1000.)*trace_scale(repair_l3)*assumption["exact_lr_fraction_saved"]+assumption["fallback_materialization_credit"] if repair_l3 else 0.
        if arm=="df":
            exact_delta=min(exact_delta,.8*old[level]["exact_seconds"])
            delta["refusal_setup"]=assumption["fallback_materialization_credit"]*exact_share
            delta["exact_fallback"]=exact_delta*exact_share-delta["refusal_setup"]
        else:
            delta["exact_fallback"]=0.
            delta["refusal_setup"]=0.
        fixtures={}
        spent=base
        for key in ("master","xc","setup","refusal_setup","exact_fallback","direct_lr","fit_force","direct_j","guess"):
            d_spent=delta[key]
            fixtures[key]={"saving_seconds":d_spent,"alone_vs_589b5c1":ref/(base-d_spent),
                           "sequential_toward_target":ref/(spent-d_spent)}
            if key not in ("guess","direct_j"):
                spent-=d_spent
        predictions.append(dict(level=level,jk=arm,bin_weights=w,component_values=c,forecasts=fixtures,
            baseline=ref/base,budget_seconds=ref/1.3,remaining_budget_seconds=max(0.,spent-ref/1.3),
            projected_seconds=spent,exact_tune_weight=(exact_share if arm=="df" else 0.)))
scenarios={}
if fallback_row:
    ff,fe=(fallback_row[k] for k in ("baseline_fitted_seconds","baseline_exact_seconds"))
    gf,ge=(fallback_row[k] for k in ("reference_fitted_seconds","reference_exact_seconds"))
    f=dev["eligible_configuration_weighted_rate"]
    lr=fallback_row["exact_lr_measured_work_seconds"]
    estimate_l3=json.loads((q/"tune-l3-estimate.json").read_text())["arms"]
    estimate_l5=json.loads((q/"tune-l5-estimate.json").read_text())["arms"]
    scale_exact=mean(trace_scale(r) for r in data.values() if r["mode"]=="gqc-trace" and "dev-exact" in r["labels"])
    for l in (3,5):
        level_delta_fit=0.
        level_delta_g4p=0.
        level_delta_exact=0.
        if l==5:
            level_delta_fit=estimate_l5["gqc-df"]["seconds_per_attempted_label"]-estimate_l3["gqc-df"]["seconds_per_attempted_label"]
            level_delta_g4p=estimate_l5["gpu4pyscf-df"]["seconds_per_attempted_label"]-estimate_l3["gpu4pyscf-df"]["seconds_per_attempted_label"]
            level_delta_exact=old[5]["exact_seconds"]-old[3]["exact_seconds"]
        X, X_e,Y,Y_e=ff+level_delta_fit,fe+level_delta_exact,gf+level_delta_g4p,ge+level_delta_g4p
        normal=(1-f)*Y+f*Y_e
        pred=next(p for p in predictions if p["level"]==l and p["jk"]=="df")
        cumulative_saving=sum(pred["forecasts"][k]["saving_seconds"] for k in ("master","xc","setup"))
        scenarios[(f"L{l}")]={
            "base_fitted_model_seconds":X, "base_exact_model_seconds":X_e,
            "reference_fitted_model_seconds":Y, "reference_exact_model_seconds":Y_e,
            "rate":f, "tune_transferred_fitted_saving_seconds":cumulative_saving, "scenarios": [],
        }
        for saved_fraction in (.25,.5,.75):
            E=max(Y_e,X_e-lr*scale_exact*saved_fraction-assumption["fallback_materialization_credit"])
            F=X-cumulative_saving
            needed=(normal/1.3-f*E)/(1-f)
            scenarios[f"L{l}"]["scenarios"].append(dict(
              exact_lr_cost_reduction_fraction=saved_fraction,
              fallback_seconds=E, fallback_R=E/Y_e,
              fitted_seconds=F, fitted_budget_at_1p30=needed,
              fitted_lr_force_extension_seconds=pred["forecasts"]["fit_force"]["saving_seconds"],
              ratio_with_fitted_lr_force=normal/((1-f)*(F-pred["forecasts"]["fit_force"]["saving_seconds"])+f*E),
              total_model_ratio=normal/((1-f)*F+f*E),
              further_fitted_saving_for_1p30_seconds=max(0,F-needed)))
(q/"phase-b-projection.json").write_text(json.dumps(dict(assumptions=assumption,
    tune=predictions, development=scenarios,
    note="Derived diagnostic what-if models. L5 dev timing is a sensitivity estimated from tune level deltas. No inferred confidence bounds. Master gets no optimization credit because timing effects did not reproduce consistently."),indent=2)+"\n")
