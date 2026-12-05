"""Model phase-A route costs and archived aggregate timing, never reserved geometries."""
import gzip
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean
import sys

pilot, phase, derived = map(Path, sys.argv[1:])
archive = pilot / "stage2/phase-a/local"

def load(path):
    return json.loads(path.read_text())

profiles = json.load(gzip.open(phase / "profiles-summary.json.gz", "rt"))["profiles"]
dev = load(pilot / "stage2/devset-v1.json")
bins = dev["bins"]
counts = load(derived / "review1-metric.json")["counts_by_bin"]
replay = load(archive / "exact-replay-budget.json")
trace = load(derived / "review1-profile.json")
exact_tune = {r["level"]: r for r in map(json.loads, (derived / "review1-tune-exact-time.jsonl").open())}
saving_grid = (0., .10, .15, .20, .25)
seed = 2026120503
draws = 10000
replay_seconds = replay["max_replay_s_for_quarter_lr_work"]
refusal_setup_credit = .10
seed_midpoint = .35
seed_sensitivity = (.25, .55)
polish_build_counts = (2, 3, 4)

def bin_index(n):
    return next(i for i,(lo,hi) in enumerate(bins) if lo <= n <= hi)

def weighted(weights, values):
    return sum(w*t for w,t in zip(weights, values, strict=True))

def normalized(values):
    return [x / sum(values) for x in values]

def multiplier_summary(record, n_streams):
    point = record["value"]
    low, high = record["ci95"]
    scale = sqrt(n_streams / 180)
    frac = (point-low)/point
    return {"point":point, "original_ci95":[low,high], "lower_over_point":low/point,
            "point_boundary":1.2*point/low, "halfwidth_at_180_scaled":(high-low)*scale/2,
            "relative_lower_gap_at_180_scaled":frac*scale,
            "scaled_point_boundary_at_180":1.2/(1-frac*scale)}

def quantiles(values):
    values = sorted(values)
    def one(p):
        f = (len(values)-1)*p
        i = int(f)
        return values[i] + (values[min(i+1,len(values)-1)]-values[i])*(f-i)
    return [one(.025), one(.975)]

def exact_costs(total, unit_seconds, builds, f1_sibling_seconds):
    nonvalue = total - builds*unit_seconds - refusal_setup_credit
    assert nonvalue > 0
    out={"incumbent":total,
         "F1_compute":nonvalue + builds*f1_sibling_seconds,
         "F1_replay":nonvalue + unit_seconds + (builds-1)*replay_seconds}
    for n in polish_build_counts:
        out[f"F2_recompute_{n}"] = nonvalue + n*unit_seconds + seed_midpoint
        out[f"F2_fast_{n}"] = nonvalue + n*f1_sibling_seconds + seed_midpoint
        out[f"F2_replay_{n}"] = nonvalue + unit_seconds + (n-1)*replay_seconds + seed_midpoint
    return out

result={}
wdev=normalized(dev["eligible_configurations_per_bin"])
rates=[sum(counts[str(b)])/(20*len(counts[str(b)])) for b in range(6)]
for level in (3, 5):
    analysis=load(archive/f"tune-l{level}-analysis.json")
    tune=load(archive/f"tune-l{level}-estimate.json")
    measure=load(pilot/f"measure/measure-wb97x-l{level}-589b5c1/stream_analyze.json")["dataset_estimate"]
    wtune=tune["bin_weights"]
    targets={}
    for arm in ("df","direct"):
        name=f"gqc-{arm}_over_gpu4pyscf-{arm}__throughput"
        targets[arm]={"tune":multiplier_summary(tune["ratios"][name],12),
                      "measure":multiplier_summary(measure["ratios"][name],60)}
    d=analysis["arms"]["gqc-df"]["per_stream"]
    g=analysis["arms"]["gpu4pyscf-df"]["per_stream"]
    paired=[[] for _ in bins]
    held=[[] for _ in bins]
    exact_record=exact_tune[level]
    exact_stream=exact_record["exact"].split(":")[1]
    t_exact=None
    for name,row in d.items():
        ref=g[name]
        assert row["steady_pass_fraction"] == ref["steady_pass_fraction"] == 1
        k=bin_index(row["natoms"])
        n=row["steady_attempts"]
        tq=row["steady_mean_all_attempts"]
        if name==exact_stream:
            fitted=(n*tq-exact_record["exact_seconds"])/(n-1)
            t_exact=(k,1/(n*len([r for r in d.values() if bin_index(r["natoms"])==k])),fitted)
            tq=fitted
        paired[k].append((tq,ref["steady_mean_all_attempts"]))
    assert t_exact is not None and all(paired)
    f=[mean(a for a,b in k) for k in paired]
    ref=[mean(b for a,b in k) for k in paired]
    for i,items in enumerate(paired):
        held[i]=[(a-f[i],b-ref[i]) for a,b in items]
    controls={}
    for p in profiles:
        if p["level"]==level and "build-control" in p["labels"] and p["mode"] in ("gqc-endpoint","g4p-endpoint"):
            controls.setdefault(p["bin"],{})[p["mode"]]=p["timing"]["seconds"]
    endpoint_scaled=[ref[b]*controls[b]["gqc-endpoint"]/controls[b]["g4p-endpoint"] for b in range(6)]
    old_mix=weighted(wtune,f)+wtune[t_exact[0]]*t_exact[1]*(exact_record["exact_seconds"]-t_exact[2])
    assert abs(old_mix - tune["arms"]["gqc-df"]["seconds_per_attempted_label"])<1e-10
    phase_delta=0. if level==3 else exact_tune[5]["exact_seconds"]-exact_tune[3]["exact_seconds"]
    slope=trace["direct_actions"][str(level)]["k_full_ms"]/1000
    tune_exact_trace=[p for p in profiles if "tune-exact" in p["labels"] and p["mode"]=="gqc-trace"][0]
    e_tune = exact_costs(exact_record["exact_seconds"],
                        mean(x["exact_K_lr_ms"] for x in tune_exact_trace["native"]["native_fock_frames"])/1000,
                        tune_exact_trace["fock_builds"], slope)
    dev_rows=[p for p in profiles if p["level"]==3 and p["mode"]=="gqc-trace" and "dev-exact" in p["labels"]]
    e_by_bin=[{} for _ in bins]
    for b in range(6):
        exact=[p for p in dev_rows if p["bin"]==b]
        e_series=[exact_costs(p["timing"]["seconds"]+phase_delta,
                    mean(x["exact_K_lr_ms"] for x in p["native"]["native_fock_frames"])/1000,
                    p["fock_builds"], slope) for p in exact]
        e_by_bin[b]={key:mean(s[key] for s in e_series) for key in e_series[0]}
    route_series={}
    for route in ("incumbent","F1_compute","F1_replay","F2_recompute_3","F2_fast_3","F2_replay_3","F3_fit"):
        curve=[]
        for save in saving_grid:
            fit=[a*(1-save) for a in f]
            et=t_exact[2]*(1-save) if route=="F3_fit" else e_tune[route]
            ed=fit if route=="F3_fit" else [d[route] for d in e_by_bin]
            yt=weighted(wtune,ref)/(weighted(wtune,fit)+wtune[t_exact[0]]*t_exact[1]*(et-t_exact[2]*(1-save)))
            yd=weighted(wdev,ref)/weighted(wdev,[(1-p)*a+p*e for p,a,e in zip(rates,fit,ed,strict=True)])
            curve.append(dict(fitted_saving=save,tune_point=yt,dev_point=yd,
                              tune_boundary=targets["df"]["tune"]["point_boundary"],
                              effective_dev_exact_cost_s=weighted(wdev,[p*e for p,e in zip(rates,ed,strict=True)])/weighted(wdev,rates)))
        route_series[route]=curve
    # Keep paired ordinary variability within each bin. Independently draw exact
    # cluster counts from the registered dev set. This model has no per-ID measure inputs.
    intervals={}
    for route, save in (("incumbent",0.),("F1_replay",.15),("F2_replay_3",.15),("F3_fit",.15)):
        rng=Random(seed)
        sim=[]
        for _ in range(draws):
            t_sum=r_sum=0.
            for b,w in enumerate(wdev):
                n=len(counts[str(b)])
                ta=ra=0.
                for _ in range(n):
                    a,r=rng.choice(held[b])
                    p=rng.choice(counts[str(b)])/20.
                    base=(f[b]+a)*(1-save)
                    full=base if route=="F3_fit" else e_by_bin[b][route]
                    ta+=(1-p)*base+p*full
                    ra+=ref[b]+r
                t_sum+=w*ta/n
                r_sum+=w*ra/n
            sim.append(r_sum/t_sum)
        ci=quantiles(sim)
        p=next(r["dev_point"] for r in route_series[route] if r["fitted_saving"]==save)
        intervals[route]={"save":save,"point":p,"projection_interval":ci,"halfwidth":(ci[1]-ci[0])/2,
                         "relative_lower_gap":(p-ci[0])/p,"point_boundary":1.2*p/ci[0]}
    result[str(level)]=dict(targets=targets, w_dev=wdev, w_tune=wtune, route_rates=rates,
        tune_fitted_bin_seconds=f, ref_bin_seconds=ref, endpoint_scaled_fit_seconds=endpoint_scaled,
        endpoint_scaled_dev_fitted_ratio=weighted(wdev,ref)/weighted(wdev,endpoint_scaled),
        primary_dev_fitted_ratio=weighted(wdev,ref)/weighted(wdev,f),
        per_bin_exact=e_by_bin, tune_exact=e_tune, grids=route_series, dev_intervals=intervals,
        baseline_combined_dev_both_arms_card_hours=3600*(weighted(wdev,ref)+weighted(wdev,[
            (1-p)*a+p*e["incumbent"] for p,a,e in zip(rates,f,e_by_bin,strict=True)]))/3600.)
print(json.dumps(dict(seed=seed,draws=draws,fit_savings=saving_grid,replay_seconds=replay_seconds,
       refusal_setup_credit=refusal_setup_credit,seed_midpoint=seed_midpoint,
       seed_sensitivity=seed_sensitivity,by_level=result),indent=2))
