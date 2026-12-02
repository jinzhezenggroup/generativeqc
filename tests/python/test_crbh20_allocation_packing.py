"""CRBH20 publishes endpoint evidence without embedding execution logs."""

import hashlib
import json
import lzma
import subprocess
import sys
from pathlib import Path

CAMPAIGN = (
    Path(__file__).resolve().parents[2] / "benchmarks/results/crbh20-cbs-20261125"
)


def test_pack_keeps_journal_diagnostics_and_original_file_hashes(
    tmp_path: Path,
) -> None:
    allocation = tmp_path / "allocation"
    allocation.mkdir()
    rows = [
        {"system": "CRBH20/01react", "cardinal": 4, "status": "started"},
        {
            "system": "CRBH20/01react",
            "cardinal": 4,
            "status": "timeout",
            "classification": "protocol_limit",
            "limit_seconds": 7200,
        },
        {"system": "CRBH20/01ts", "cardinal": 4, "status": "started"},
    ]
    torn = '{"system":"CRBH20/01ts"'
    files = {
        "provenance.json": b'{"systems":["CRBH20/01react","CRBH20/01ts"]}\n',
        "endpoints.jsonl": (
            "".join(json.dumps(row) + "\n" for row in rows) + torn
        ).encode(),
        "process.txt": b"private process log\n" * 1024,
    }
    for name, data in files.items():
        (allocation / name).write_bytes(data)
    output = tmp_path / "compact.json.xz"
    subprocess.run(
        [
            sys.executable,
            str(CAMPAIGN / "pack_raw.py"),
            "cpu",
            str(allocation),
            str(output),
            "--assets-path",
            str(tmp_path),
        ],
        check=True,
    )
    packed = lzma.decompress(output.read_bytes())
    bundle = json.loads(packed)
    assert bundle["journals"] == {"endpoints.jsonl": rows}
    assert bundle["torn_final_lines"] == {"endpoints.jsonl": torn}
    assert bundle["acquired_sha256"] == {
        name: hashlib.sha256(data).hexdigest() for name, data in files.items()
    }
    assert b"private process log" not in packed
    assert (allocation / "process.txt").read_bytes() == files["process.txt"]
