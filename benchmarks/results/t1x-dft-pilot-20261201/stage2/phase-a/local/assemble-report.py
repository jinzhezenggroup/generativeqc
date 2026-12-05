"""Close the diagnostic report with paired light traces, projections and ledger."""
import json
from pathlib import Path
import sys

q, report = map(Path, sys.argv[1:])
doc = report.read_text()
assert "## Phase B proposal" not in doc
tables = (q / "closeout-tables.md").read_text()
light, after_light = tables.split("### Alternating L3 DF timing rechecks")
alternating, windows = after_light.split("## H100 windows")
windows_receipt = json.loads((q / "windows-final.json").read_text())
last_window = windows_receipt["windows"][-1]
light_records = json.loads((q / "coarse-comparison.json").read_text())
scenarios = json.loads((q / "phase-b-projection.json").read_text())

def light_ratio(kind, level):
    row = next(r for r in light_records if r["jk"] == kind and r["level"] == level)
    a, b = list(row["arms"].values())
    return a["coarse_xc_ms"] / b["coarse_xc_ms"]

def heavy_ratio(kind, level):
    row = next(r for r in light_records if r["jk"] == kind and r["level"] == level)
    a, b = list(row["arms"].values())
    return a["detailed_xc_ms"] / b["detailed_xc_ms"]

light_interp = f"""The light pass used native CUDA events without the progress and host journals. GPU4PySCF retained synchronized outer phase timers and removed inner AO, density, point and scatter wrappers. The light XC ratios are {light_ratio("df", 3):.2f}× and {light_ratio("df", 5):.2f}× for DF and {light_ratio("direct", 3):.2f}× and {light_ratio("direct", 5):.2f}× for Direct. For the same Direct controls the detailed ratios were {heavy_ratio("direct", 3):.2f}× and {heavy_ratio("direct", 5):.2f}×. Use light inclusive timings to judge the cross-engine difference and detailed traces to locate GQC work. The latter do not isolate intrinsic libxc throughput or the cost of one host synchronization.

The zero-weight alignment points in GPU4PySCF's `dft/gen_grid.py:53,557–565,637–645` explain why the reported grid sizes can differ slightly. The GQC Direct path visits slightly fewer active point–AO pairs than fitted DF on these controls but executes about four times as many projection tiles. It uses the smaller tiled schedule and never published resident AO panels here. That makes launch granularity, materialization, and FP64 density/potential scheduling better first targets than a new grid pruning or basis-screening cutoff. The detailed timing places more of fitted XC in potential assembly than in AO evaluation or the point functional. Preserve the quadrature and its force response. Sources `stage2/phase-a/coarse{{,-native}}.jsonl.gz`, `coarse-comparison.json` and `xc-work.json`.
"""

reruns = json.loads((q / "master-repeat-controls.json").read_text())
d = ", ".join(f'{1000*r["median_paired_base_minus_master_seconds"]:+.1f} ms' for r in reruns.values())
alternating_interp = f"""The additional paired medians (base minus master) were {d}. The exact-cohort same-master opt-out medians were −0.14 ms for DF and +8.34 ms for Direct, with one 693 ms Direct difference inflating the arithmetic mean. The control repeats and same-master selection checks give no reproducible acceleration on this through-d workload from #3523. No energy difference in these rechecks or the wider master comparison was above 1e-10 Eh. Sources `stage2/phase-a/coarse-commands.tsv`, `coarse{{,-native}}.jsonl.gz`, `master-repeat-controls.json` and `master-timing-sensitivity.json`.

Step 3 complete at {last_window["end_utc"]}. The final light-trace and alternating diagnostic invocations all exited 0. Their data are separate from the frozen timings.
"""
# Preserve the original detailed tables. Insert the lower-overhead evidence next to
# the claim it qualifies, then the alternating rechecks after the master comparison.
anchor = "\n## Exact LR fallback profile and oracle"
doc = doc.replace(anchor, "\n"+light.strip()+"\n\n"+light_interp+anchor, 1)
anchor = "\n## Guess ablations with both work counters"
doc = doc.replace(anchor, "\n### Alternating L3 DF timing rechecks"+alternating+alternating_interp+anchor, 1)
intro = (q / "phase-b-ranking.md").read_text()
close = (q / "phase-b-followup.md").read_text()
l3 = scenarios["development"]["L3"]["scenarios"][1]
l5 = scenarios["development"]["L5"]["scenarios"][1]
model_note = f"""
The fitted endpoint column is before the proposed fitted-LR force work. The second ratio includes that work. At 50% isolated exact LR savings, the model gives R = {l3['fallback_R']:.3f} (L3) and {l5['fallback_R']:.3f} (L5), and aggregate development point ratios of {l3['ratio_with_fitted_lr_force']:.4f} and {l5['ratio_with_fitted_lr_force']:.4f} after all modeled fitted savings. L5 development exposure is a sensitivity using the measured L3 route cohort and tune level deltas. Every exact-route development profile used in this model is L3. The full development test will supply independent L5 data. The model and its measured denominators are in `phase-b-projection.json`, built by `phase_b_projection.py` from the recorded traces, predictor, and original tune estimators. Values in the table are scenarios for design, with no inferred confidence limits.

"""
doc += intro+(q / "phase-b-tables.md").read_text()+"\n"+model_note+close+(q / "phaseb-design.md").read_text()
doc += "\n## H100 windows"+windows
doc += """
The ledger is `wb97x-20261203/windows.txt` on qz. The `s2r1-` windows, per-phase exits and raw command ledgers are under `stage2/phase-a`. The CPU measurements and indexed evidence here refer to the pilot worktree, the same shared path, and `/tmp/gqc-s2r1a` locally. No measure or extension reaction was run, profiled or diagnosed, and no production source patch or external submission was made. Phase A ends with this report for Claude's review.
"""
report.write_text(doc)
