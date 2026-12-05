"""Render what-if costs and tune ratios from the trace-based model."""
from pathlib import Path
import json
import sys
q=Path(sys.argv[1])
d=json.loads((q/"phase-b-projection.json").read_text())
labels={"master":"Master recency, zero forecast credit",
        "xc":"Compact FP64 XC scheduling",
        "setup":"Fitted three-center setup",
        "exact_fallback":"Standalone exact LR",
        "refusal_setup":"Avoid duplicate setup on erf refusal",
        "fit_force":"Fitted LR analytic force scheduling",
        "direct_j":"Direct J alternative",
        "direct_lr":"Exact LR on ordinary Direct",
        "guess":"Cold guess work bound"}
order=("master","xc","setup","refusal_setup","exact_fallback","direct_lr","fit_force","direct_j","guess")
def dr(c,kind):
    f=c["forecasts"][kind]
    return f'{1000*f["saving_seconds"]:+.1f} ms, {f["alone_vs_589b5c1"]:.4f}×'
def end(c):
    return f'{1000*c["remaining_budget_seconds"]:.1f} ms'
t=d["tune"]
print("| Change | L3 DF | L3 Direct | L5 DF | L5 Direct |")
print("| --- | ---: | ---: | ---: | ---: |")
for key in order:
    print("| "+labels[key]+" | "+" | ".join(dr(c,key) for c in t)+" |")
print("| Combined scenario, excluding Direct J and guess alternatives | "+" | ".join(f'{c["forecasts"]["fit_force"]["sequential_toward_target"]:.4f}×' for c in t)+" |")
print("| Additional saving needed for point 1.30 in sequential scenario | "+" | ".join(end(c) for c in t)+" |")
print()
print("| Development sensitivity | Exact LR work saved | Exact endpoint s | Exact endpoint R | Fitted endpoint s | Aggregate ratio before / with fitted LR force | Further fitted saving after fitted LR force to point 1.30 |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for level,c in d["development"].items():
    for s in c["scenarios"]:
        print(f'| {level} | {s["exact_lr_cost_reduction_fraction"]:.0%} | {s["fallback_seconds"]:.3f} | {s["fallback_R"]:.3f} | {s["fitted_seconds"]:.3f} | {s["total_model_ratio"]:.4f} / {s["ratio_with_fitted_lr_force"]:.4f} | {1000*max(0,s["further_fitted_saving_for_1p30_seconds"]-s["fitted_lr_force_extension_seconds"]):.1f} ms |')
