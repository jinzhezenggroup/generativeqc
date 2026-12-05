"""Select the exact successful build for each current diagnostic branch."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    expected = {
        name: revision
        for name, _, revision in (
            line.split("\t") for line in (root / "heads.tsv").read_text().splitlines()
        )
    }
    by_revision = {
        revision: (key, int(code))
        for key, revision, code in (
            line.split("\t") for line in (root / "build-outcomes.tsv").read_text().splitlines()
        )
    }
    locks = json.loads((root / "source-lock.json").read_text())
    configs, summary = {}, {}
    for name, revision in expected.items():
        key, status = by_revision[revision]
        if status != 0:
            raise ValueError(f"requested build {name} at {revision} exited {status}")
        receipt = root / f"build-{key}"
        build = json.loads((receipt / "build.json").read_text())
        source = json.loads((receipt / "source.json").read_text())
        assert build["status"] == "BUILD_PASS_SCIENCE_NOT_RUN"
        assert source["revision"] == revision == locks[name]["revision"]
        assert source["native_source_identity"] == locks[name]["native_source_identity"]
        assert source["tree"] == locks[name]["tree"]
        artifact = Path((receipt / "artifact").read_text().strip())
        assert artifact.name == f"build-{revision[:7]}"
        configs[name] = str(artifact / "campaign-config-g4p-latest.json")
        summary[name] = {
            "receipt_key": key,
            "source_revision": revision,
            "native_source_identity": source["native_source_identity"],
            "library_sha256": build["library_sha256"],
            "audit": build["aot_audit"],
        }
    window_files = sorted(root.glob("build-*/window"))
    windows = []
    for file in window_files:
        start, end, node, label, code = file.read_text().strip().split("\t")
        tick = datetime.fromisoformat(start.replace("Z", "+00:00"))
        stop = datetime.fromisoformat(end.replace("Z", "+00:00"))
        seconds = (stop - tick).total_seconds()
        windows.append({
            "source": str(file.relative_to(root)),
            "start": start, "end": end, "node": node, "label": label, "exit": int(code),
            "seconds": seconds, "card_hours": seconds / 3600,
        })
    with (root / "campaign-configs.json").open("x") as result:
        json.dump(configs, result, indent=2)
        result.write("\n")
    print(json.dumps({
        "builds": summary,
        "windows": windows,
        "build_card_hours": sum(entry["card_hours"] for entry in windows),
    }, indent=2))


if __name__ == "__main__":
    main()
