"""Extract the phase-A development-only nearest-mode and stream-count receipt."""
import json
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).open()]
streams = {}
for row in rows:
    b, n, exact = streams.setdefault(row["stream"], (row["bin"], 0, 0))
    streams[row["stream"]] = (b, n + 1, exact + row["predicted_exact"])
assert len(rows) == 3600 and len(streams) == 180 and all(n == 20 for _, n, _ in streams.values())
spectra = []
for row in rows:
    if row["predicted_exact"]:
        diag = row["erf"]
        largest = diag["lambda_max"]
        spectra.append(dict(id=row["id"], bin=row["bin"], lambda_max=largest,
                            incumbent_cutoff=1e-10*largest,
                            nearest_signed_gap=diag["closest_relative"]*largest,
                            guard_radius=diag["relative_guard_radius"]*largest,
                            rank=diag["retained_rank"]))
assert len(spectra) == 54
json.dump(dict(spectra=spectra,counts_by_bin={b: sorted(k for i, _, k in streams.values() if b == i)
                                           for b in range(6)}), sys.stdout, indent=2)
