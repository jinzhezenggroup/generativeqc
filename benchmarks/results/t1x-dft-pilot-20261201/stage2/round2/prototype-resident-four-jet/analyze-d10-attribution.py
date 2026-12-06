"""Audit the fitted-only D9 versus D10 endpoint comparison on qz."""

from collections import Counter
import csv
import importlib
import json
from pathlib import Path
import sys


def main():
    archive, decision, d9, out, existing, helpers = map(Path, sys.argv[1:])
    sys.path.insert(0, str(existing))
    sys.path.insert(0, str(helpers))
    auditor = importlib.import_module("read-optional")
    unpack = auditor.audit.unpack_json
    attributions = []

    def fitted_stream(path, wanted):
        for name, value in unpack(path, wanted):
            if name == "cohort.json":
                rows = json.loads(value)
                if Counter(row["role"] for row in rows) != {"fitted": 8, "exact": 13}:
                    raise ValueError("unexpected registered parent cohort")
                value = json.dumps([row for row in rows if row["role"] == "fitted"])
            elif name == "comparisons.json":
                attributions.extend(json.loads(value)["tile-increment"])
            yield name, value

    auditor.audit.unpack_json = fitted_stream
    result = auditor.verify_archive(archive, "tile-increment")
    prior, locked = (json.loads(path.read_text()) for path in (d9, decision))
    if attributions != [prior["flags"], locked["flags"]]:
        raise ValueError("attribution flag record differs from D9 and D10")
    if result["checks"]["config_hashes"] != [locked["cfg_sha256"]]:
        raise ValueError("attribution used a different binary configuration")
    for level, roles in result["levels"].items():
        rows = [row for row in result["rows"] if row["level"] == level]
        roles["fitted"]["resolved_positive"] = sum(row["saving_s"] > row["spread_s"] for row in rows)
    out.mkdir()
    (out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (out / "PAIRS.tsv").open("w", newline="") as handle:
        fields = ("level", "route", "id", "n", "incumbent_s", "candidate_s", "saving_s", "spread_s")
        table = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore",
                               delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(result["rows"])


if __name__ == "__main__":
    main()
