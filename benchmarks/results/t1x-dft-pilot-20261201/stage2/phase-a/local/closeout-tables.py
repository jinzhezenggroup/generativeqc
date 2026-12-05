"""Render low-overhead XC controls, repeated endpoint checks, and H100 ledger."""
import gzip
import json
from pathlib import Path
from statistics import median
import sys

q = Path(sys.argv[1])
c = json.loads((q / "coarse-comparison.json").read_text())
assert len(c) == 4, c
print("## Lower-overhead XC cross-check")
print()
print("| Condition | Controls | Light GQC / G4P XC ms/build | Light GQC/G4P | Detailed GQC/G4P on same controls | Light trace / plain E+F, GQC / G4P | Detailed trace / plain E+F, GQC / G4P |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in c:
    arms = list(r["arms"].values())
    a, b = arms
    light_ratio = a["coarse_xc_ms"]/b["coarse_xc_ms"]
    heavy_ratio = a["detailed_xc_ms"]/b["detailed_xc_ms"]
    print(f'| L{r["level"]} {r["jk"]} | {r["n"]} | {a["coarse_xc_ms"]:.3f} / {b["coarse_xc_ms"]:.3f} | {light_ratio:.3f} | {heavy_ratio:.3f} | '
          f'{a["coarse_over_plain_median"]:.3f} / {b["coarse_over_plain_median"]:.3f} | '
          f'{a["detailed_over_plain_median"]:.3f} / {b["detailed_over_plain_median"]:.3f} |')
print()
work = json.loads((q / "xc-work.json").read_text())
print("| GQC XC work | Mean grid points GQC / G4P | Mean projection tiles | Mean active point–AO visits (millions) | Max resident AO bytes |")
print("| --- | ---: | ---: | ---: | ---: |")
for condition, w in work.items():
    print(f'| {condition} | {w["mean_grid_points_gqc"]:.1f} / {w["mean_grid_points_g4p"]:.1f} | '
          f'{w["projection_tiles"]:.3f} | {w["ao_visits"]/1e6:.3f} | {w["max_resident_bytes"]} |')
print()
print("### Alternating L3 DF timing rechecks")
print()
print("| Frame | 589b5c1 times (s) | Master times (s) | Median paired base minus master (ms) | Max abs ΔE (Eh) | Max abs ΔF (Eh/Bohr) |")
print("| --- | ---: | ---: | ---: | ---: | ---: |")
profiles = json.load(gzip.open(q / "profiles-summary.json.gz", "rt"))["profiles"]
pairs = {(r["id"], r["mode"]):r for r in profiles if "rerun-" in r["mode"] and r["level"]==3}
ids = sorted({sid for sid, mode in pairs})
assert len(ids) == 2 and len(pairs) == 12, pairs.keys()
repeats = {}
for sid in ids:
    base, master = ([pairs[sid, f"{name}-rerun-{i}"] for i in (1, 2, 3)] for name in ("df", "df-latest"))
    ta, tb = ([r["timing"]["seconds"] for r in arm] for arm in (base, master))
    energy = max(abs(a["energy"]-b["energy"]) for a,b in zip(base, master, strict=True))
    force = max(abs(x-y) for a,b in zip(base, master, strict=True)
                for u,v in zip(a["forces"],b["forces"],strict=True)
                for x,y in zip(u,v,strict=True))
    delta=median(x-y for x,y in zip(ta,tb,strict=True))
    repeats[sid]={"base_seconds":ta,"master_seconds":tb,"median_paired_base_minus_master_seconds":delta,
                  "max_abs_dE_eh":energy,"max_abs_dF_eh_per_bohr":force}
    print(f'| {sid} | '+", ".join(f"{t:.6f}" for t in ta)+" | "+", ".join(f"{t:.6f}" for t in tb)
          +f" | {1000*delta:+.3f} | {energy:.4g} | {force:.4g} |")
(q / "master-repeat-controls.json").write_text(json.dumps(repeats,indent=2)+"\n")
print()
print("## H100 windows")
print()
print("| Ledger label | Start UTC | End UTC | Node | Exit | Card-hours |")
print("| --- | --- | --- | --- | ---: | ---: |")
windows=json.loads((q / "windows-final.json").read_text())
for w in windows["windows"]:
    print(f'| `{w["label"]}` | {w["start_utc"]} | {w["end_utc"]} | {w["node"]} | {w["exit_code"]} | {w["h100_card_hours"]:.6f} |')
print()
print(f'Total logged H100 allocation during the windows was **{windows["total_h100_card_hours"]:.6f} card-hours**, '
      f'including {windows["build_hours"]:.6f} for the container-local build. '
      'The sum includes recorded failed orchestration windows and excludes idle notebook time.')
print()
