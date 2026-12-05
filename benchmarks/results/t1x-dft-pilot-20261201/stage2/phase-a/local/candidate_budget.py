"""Diagnostics-only endpoint budgets. Fractions are sensitivity scenarios."""
from collections import defaultdict
from gzip import open as gzopen
import json
from pathlib import Path
from statistics import mean
import sys
q=Path(sys.argv[1])
all_data=json.load(gzopen(q/"profiles-summary.json.gz","rt"))
p={(r["level"],r["mode"],r["id"]):r for r in all_data["profiles"]}
base_rate=json.loads((q/"predictor-summary.json").read_text())["eligible_configuration_weighted_rate"]
arm_map={"df":"gqc-endpoint","direct":"gqc-direct-endpoint"}
def per_build(x,f):
    native=x["native"]["native_fock_frames"]
    return mean(r.get(f) or 0 for r in native[1:]) if len(native)>1 else 0.
def fraction(a,b):
    return a/b if b else 0.
def dur(x):
    return x["timing"]["seconds"]
def avg(rows,f):
    return mean(f(x) for x in rows) if rows else None
def setups(r):
    return (r.get("initial_guess") or {}).get("preparation_seconds",0.)
def profile_rows(level,mode,label=None):
    found=[r for (l,m,k),r in p.items() if l==level and m==mode and (not label or label in r["labels"])]
    return [r for r in found if r.get("converged")]
budgets=[]
for target in json.loads((q/"tune-targets.json").read_text()):
    level=target["level"]
    jk=target["jk"]
    df=jk=="df"
    diag=profile_rows(level,arm_map[jk],"build-control")
    if not diag: continue
    est=json.loads((q/f"tune-l{level}-estimate.json").read_text())
    weights=est["bin_weights"]
    def weighted(f):
        bins=defaultdict(list)
        for r in diag:
            value=f(r)
            if value is not None: bins[r["bin"]].append(value)
        numerator=sum(weights[b]*mean(vals) for b,vals in bins.items())
        coverage=sum(weights[b] for b in bins)
        return numerator/coverage if coverage else None
    def projected_gain(values):
        return weighted(lambda r:values.get(r["id"]))
    def master_diff(r):
        left=p.get((level,jk,r["id"]))
        right=p.get((level,jk+"-latest",r["id"]))
        if left and right:
            return dur(left)-dur(right)
    def guess_diff(r):
        if df: return None  # MINAO seed comparison must come from the matched prepared run.
        n=p.get((level,"gqc-direct-endpoint-minao",r["id"]))
        if n and n.get("fock_builds") is not None and r.get("fock_builds") is not None:
            return (r["fock_builds"]-n["fock_builds"])*per_build(r,"wall_ms")/1000. - setups(n)+setups(r)
    def ao_upper(r):
        return (r["iterations"]-1)*per_build(r,"xc_ao_ms")/1000.
    def xc_rem(r):
        return max(0.,per_build(r,"xc_device_ms")-sum(per_build(r,k) for k in
            ("xc_ao_ms","xc_density_ms","xc_libxc_points_ms","xc_potential_ms")))
    force_lower=None
    if df:
        force_lower=weighted(lambda r:0.5*min(r["native"]["force_term_ms"].get("J",0.),
                                               r["native"]["force_term_ms"].get("K_full",0.))/1000.)
    opt={
        "latest_master_measured_diagnostic_delta":weighted(master_diff),
        "native_MINAO_observed_build_delta_after_setup":weighted(guess_diff),
        "resident_AO_optimistic_alone_upper_bound":weighted(ao_upper),
        "resident_AO_plus_half_unattributed_XC_scenario":weighted(lambda r:0.75*ao_upper(r)+0.5*r["iterations"]*xc_rem(r)/1000.),
        "half_smaller_full_range_force_component_scenario":force_lower,
    }
    if not df:
        # Exact LR workload budget. The later master trace is preferred when available.
        qq="direct-latest-endpoint"
        later=profile_rows(level,qq,"build-control")
        def lr_scenario(r):
            qrow=p.get((level,qq,r["id"])) if later else r
            if qrow is None: return None
            return .25*(qrow["iterations"]*per_build(qrow,"exact_K_lr_ms")+qrow["native"]["exact_lr_force_ms"])/1000.
        opt["quarter_isolated_exact_LR_scenario"]=weighted(lr_scenario)
    x=target["baseline_steady_seconds"]
    g=target["reference_seconds"]
    row=dict(level=level,jk=jk,baseline_seconds=x,ref_seconds=g,
             required_savings_to_point=x-g/1.3,n_profiled=len(diag),
             candidates={key:None if save is None else {"saving_seconds":save,"forecast_ratio":g/(x-save)}
                         for key,save in opt.items()})
    budgets.append(row)

exact=profile_rows(3,"gqc-trace","dev-exact")
fit=profile_rows(3,"gqc-trace","dev-matched")
ref_e=profile_rows(3,"g4p-trace","dev-exact")
ref_f=profile_rows(3,"g4p-trace","dev-matched")
fallback=None
if exact and fit and ref_e and ref_f:
    whole=avg(exact,dur); other=avg(ref_e,dur)
    fitted=avg(fit,dur); paired_fitted=avg(ref_f,dur)
    f=base_rate
    cpu_gpu4p=(1-f)*paired_fitted+f*other
    actual_lr=avg(exact,lambda r:(r["iterations"]*per_build(r,"exact_K_lr_ms")+r["native"]["exact_lr_force_ms"])/1000.)
    target=cpu_gpu4p/1.3
    fitted_target_if_fallback_parity=(target-f*other)/(1-f)
    fallback={"weighted_rate":f,"reference_fitted_seconds":paired_fitted,"reference_exact_seconds":other,
              "baseline_fitted_seconds":fitted,"baseline_exact_seconds":whole,
              "target_mixed_seconds":target, "fit_budget_at_exact_parity":fitted_target_if_fallback_parity,
              "exact_lr_measured_work_seconds":actual_lr,
              "fallback_cost_ratio_scenarios":{str(gain):(whole-gain*actual_lr)/other for gain in (.25,.50,.75)},
              "predicted_mixed_point_at_15pct_fitted_and_50pct_exact_lr":
                 cpu_gpu4p/((1-f)*.85*fitted+f*(whole-.5*actual_lr)),
              "note":"Cohort-mean sensitivity only, correlated streams and CI are separately evaluated by the frozen estimator."}
out={"candidate_tune_forecasts":budgets,"fallback_diagnostic_sensitivity":fallback}
(q/"candidate-budget.json").write_text(json.dumps(out,indent=2)+"\n")
