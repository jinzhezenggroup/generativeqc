"""Configuration-weighted estimate from a block other than the measure block (run on qz CPU).

Usage: python -I preliminary_estimate.py ANALYSIS.json MANIFEST.json BLOCK OUTPUT.json

ANALYSIS.json is a stream_analyze.py output. The same ``dataset_estimate`` as
for the measure block is applied to the streams of BLOCK. The tune block has
two streams per bin and adds forced endpoint structures to the systematic
sample, so its figures are preliminary: they show the size of an effect and
are not the dataset estimate of the protocol.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from stream_analyze import dataset_estimate


def main(analysis_path: str, manifest_path: str, block: str, output: str) -> None:
    analysis = json.loads(Path(analysis_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    reports = {arm: report for arm, report in analysis["arms"].items() if "energy" not in arm}
    out = dataset_estimate(reports, manifest, block)
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"streams_per_bin": out["streams_per_bin"], "ratios": out["ratios"],
                      "arms": {a: {k: v for k, v in row.items() if not k.startswith("bin_")}
                               for a, row in out["arms"].items()}}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
