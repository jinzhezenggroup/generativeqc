"""Preserve endpoint journals and acquired-file identities, not process logs."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

from protocol import sha


def redact(text: str, assets_path: str, python_root: str | None) -> str:
    if python_root:
        text = text.replace(python_root, "$GQC_PYTHON")
    return text.replace(assets_path, "$GQC_ASSETS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("gpu", "cpu"))
    parser.add_argument("allocation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument(
        "--python-root", help="Interpreter installation prefix to redact"
    )
    args = parser.parse_args()
    allocation = args.allocation
    sources = [allocation / "provenance.json", *sorted(allocation.glob("*.jsonl"))]
    files = {path.name: path.read_bytes() for path in sources}
    sanitized = {
        name: redact(
            contents.decode(errors="replace"), args.assets_path, args.python_root
        )
        for name, contents in files.items()
    }
    journals, torn = {}, {}
    for name, text in sanitized.items():
        if not name.endswith(".jsonl"):
            continue
        lines = text.splitlines()
        rows = []
        for number, line in enumerate(lines, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if number != len(lines) or text.endswith("\n"):
                    raise
                torn[name] = line
        journals[name] = rows
    bundle = {
        "kind": args.kind,
        "provenance": json.loads(sanitized["provenance.json"]),
        "journals": journals,
        "torn_final_lines": torn,
        "acquired_sha256": {
            name: hashlib.sha256(contents).hexdigest()
            for name, contents in files.items()
        },
    }
    # Logs stay in the acquisition directory. Stream their original bytes into
    # the hash without reading them into the JSON or the packer's memory.
    bundle["acquired_sha256"].update(
        (path.name, sha(path)) for path in sorted(allocation.glob("*.txt"))
    )
    if not bundle["journals"] or not bundle["provenance"]["systems"]:
        raise ValueError("allocation has no endpoint journal")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(args.output, "xt", preset=6) as stream:
        json.dump(bundle, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
