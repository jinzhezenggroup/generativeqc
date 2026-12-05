from collections import defaultdict
from gzip import open as gzopen
from pathlib import Path
from statistics import mean
import json
import sys

root = Path(sys.argv[1])
profiles = json.load(gzopen(root / "profiles-summary.json.gz", "rt"))["profiles"]
work = {}
for level in (3, 5):
    for arm in ("df", "direct"):
        mode = "gqc-endpoint" if arm == "df" else "gqc-direct-endpoint"
        rows = [r for r in profiles if r["mode"] == mode and r["level"] == level]
        facts = [r["native"]["xc_facts"][0] for r in rows]
        g4p = [r for r in profiles if r["mode"] == mode.replace("gqc", "g4p") and r["level"] == level]
        work[f"L{level} {arm}"] = {
            "rows": len(rows),
            "mean_grid_points_gqc": mean(r["grid_points"] for r in rows),
            "mean_grid_points_g4p": mean(r["grid_points"] for r in g4p),
            "projection_tiles": mean(r["xc_projection_tiles"] for r in facts),
            "ao_visits": mean(r["xc_point_ao_visits"] for r in facts),
            "ao_pair_terms": mean(r["xc_matrix_projection_fma_pairs"] for r in facts),
            "max_resident_bytes": max(r["xc_resident_ao_bytes"] for r in facts),
        }
(root / "xc-work.json").write_text(json.dumps(work, indent=2) + "\n")
print(json.dumps(work, indent=2))
