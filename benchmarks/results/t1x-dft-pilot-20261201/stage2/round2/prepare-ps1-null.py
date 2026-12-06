"""Freeze the null's expected values using the original zero-credit reducer."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys


def main():
    pilot, output = map(Path, sys.argv[1:])
    root = pilot / "stage2"
    rows = json.loads((root / "round2/receipts/ps1-packed-single/summary.json").read_text())
    original = root / "phase-b/resume/addendum4"
    receipts = output / "c1-null"
    receipts.mkdir(parents=True)
    for row in rows:
        row["median_seconds"]["candidate"] = row["median_seconds"]["incumbent"]
        row["paired_median_s"] = 0.0
        for pair in row["pairs"]:
            pair["candidate"] = deepcopy(pair["incumbent"])
    null = receipts / "null-summary.json"
    null.write_text(json.dumps(rows, indent=2) + "\n")
    saved = json.loads((original / "project-df-p3-tile.json").read_text())["levels"]
    reference = subprocess.check_output(
        [sys.executable, "-I", "-B", str(original / "project_df.py"),
         str(root / "phase-a/local"), str(output), "null", "null"],
        text=True,
    )
    computed = json.loads(reference)["levels"]
    expected = {
        "reference": str(original / "project_df.py"),
        "convention": "zero fitted credit with PS-1 incumbent exact endpoints",
        "levels": {
            level: {
                "archived_c1_zero_credit": saved[level]["scenarios"]["zero"],
                "expected": record["scenarios"]["zero"],
                "exact_inputs_s": record["dev_exact_endpoint_seconds_by_bin"],
                "tune_exact_input_s": record["tune_exact_endpoint_seconds"],
            }
            for level, record in computed.items()
        },
    }
    (output / "null-expected.json").write_text(json.dumps(expected, indent=2) + "\n")


if __name__ == "__main__":
    main()
