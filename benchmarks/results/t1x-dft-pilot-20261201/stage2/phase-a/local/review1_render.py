"""Format the checked thresholds and scenario tables from the JSON receipt."""
import json
from pathlib import Path
import sys

root, pilot = map(Path, sys.argv[1:])
data = json.loads((root / "review1-projection.json").read_text())["by_level"]
print("| Arm | Tune lower/point | Tune point boundary | Measure lower/point | Measure point boundary | Native tune saving to boundary |")
print("| --- | ---: | ---: | ---: | ---: | ---: |")
for level, row in data.items():
    p = pilot / f"stage2/phase-a/local/tune-l{level}-estimate.json"
    est = json.loads(p.read_text())
    for arm in ("df", "direct"):
        t = row["targets"][arm]["tune"]
        m = row["targets"][arm]["measure"]
        current = est["arms"]["gqc-"+arm]["seconds_per_attempted_label"]
        time_save = current*(1-t["point"]/t["point_boundary"])
        print(f'| L{level} {arm.upper()} | {t["lower_over_point"]:.6f} | {t["point_boundary"]:.6f} | '
              f'{m["lower_over_point"]:.6f} | {m["point_boundary"]:.6f} | {1000*time_save:.1f} ms |')
print()
print("Sources `local/tune-l{3,5}-estimate.json`, the first-measure aggregate `stream_analyze.json` in each WB97X level, and `local/review1-projection.json`. Using a round point target of 1.30 leaves a small margin across the two Direct tune arms.")
print()
print("| Atom-count bin | Development weight | Exact share | L3 fitted GQC / reference s | L5 fitted GQC / reference s |")
print("| --- | ---: | ---: | ---: | ---: |")
for b, label in enumerate(("4–9","10–11","12–13","14–15","16–17","18–23")):
    a, c = data["3"], data["5"]
    print(f'| {label} | {a["w_dev"][b]:.5f} | {a["route_rates"][b]:.4%} | '
          f'{a["tune_fitted_bin_seconds"][b]:.4f} / {a["ref_bin_seconds"][b]:.4f} | '
          f'{c["tune_fitted_bin_seconds"][b]:.4f} / {c["ref_bin_seconds"][b]:.4f} |')
print()
print("| Fallback scenario | Level | Exact cost s, development | Point ratio at 0% fitted saving | 10% | 15% | 20% | 25% |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for label,key in (
    ("Incumbent exact", "incumbent"), ("F1 compute at sibling", "F1_compute"),
    ("F1 replay", "F1_replay"), ("F2 three builds, incumbent recurrence", "F2_recompute_3"),
    ("F2 three builds, sibling-speed recurrence", "F2_fast_3"),
    ("F2 three builds, replay", "F2_replay_3"), ("F3 fitted cost scenario", "F3_fit")):
    for level,row in data.items():
        values=row["grids"][key]
        vals = " | ".join(f'{r["tune_point"]:.4f} / {r["dev_point"]:.4f}' for r in values)
        cell = f'{values[0]["effective_dev_exact_cost_s"]:.3f}'
        if key=="F3_fit":
            cell += " before saving"
        print(f'| {label} | L{level} | {cell} | {vals} |')
print()
print("Point-ratio cells are **tune / development**. This table models DF. The Direct arms have no DF-route substitution.")
print()
print("## 6. Interval width and baseline cost")
print()
print("| Level | Measure-scaled 95% half-width to 180 | Tune-scaled half-width to 180 | Dev baseline model half-width | Baseline model lower/point | Baseline-shaped required point | F1 replay + 15% model half-width |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for l,row in data.items():
    t,m=(row["targets"]["df"][k] for k in ("tune","measure"))
    b=row["dev_intervals"]["incumbent"]
    f=row["dev_intervals"]["F1_replay"]
    print(f'| L{l} | {m["halfwidth_at_180_scaled"]:.4f} | {t["halfwidth_at_180_scaled"]:.4f} | '
          f'{b["halfwidth"]:.4f} | {1-b["relative_lower_gap"]:.4f} | {b["point_boundary"]:.4f} | {f["halfwidth"]:.4f} |')
