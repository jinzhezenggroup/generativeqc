"""Seal the C-only declaration against the completed qualification."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys


def compressed_content(path):
    with gzip.open(path, "rb") as source:
        return source.read()


def main(receipt_dir):
    receipt_dir = Path(receipt_dir)
    declaration = json.loads((receipt_dir / "qualification-inputs.json").read_text())
    stage = receipt_dir / "qualification"
    if (stage / "exit").read_text().strip() != "0":
        raise ValueError("qualification must exit 0 before the timing declaration")
    controls = compressed_content(stage / "qualification.jsonl.gz")
    oracles = compressed_content(stage / "oracles.json.gz")
    keys = [(level, entry["id"]) for level in declaration["levels"]
            for entry in declaration["controls"]]
    for records in (list(map(json.loads, controls.splitlines())), json.loads(oracles)):
        if [(row["level"], row["id"]) for row in records] != keys:
            raise ValueError("qualification or oracle control inventory changed")
    declaration.pop("timing_authority")
    declaration["authority"] = "Addendum 18a, edd8af46f"
    declaration["qualification_sha256"] = sha256(controls).hexdigest()
    declaration["oracles_sha256"] = sha256(oracles).hexdigest()
    declaration["qualification_window"] = (stage / "window").read_text().strip().split("\t")
    for arm, lock in declaration["arms"].items():
        snapshot = stage / f"native-{arm}.json"
        native = json.loads(snapshot.read_text())
        if native["revision"] != lock["revision"]:
            raise ValueError(f"snapshot revision changed for {arm}")
        lock["native_readback_sha256"] = sha256(snapshot.read_bytes()).hexdigest()
    with (receipt_dir / "declared-timing.json").open("x") as result:
        json.dump(declaration, result, indent=2, allow_nan=False)
        result.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
