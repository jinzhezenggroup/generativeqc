"""A small publication checks summaries; missing raw never earns raw qualification."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

from benchmarks.cc_cupti_capsule import ORACLE_SHA, compressed_json
from benchmarks.cc_trace_reader import InvalidTrace

BUNDLE = (
    Path(__file__).resolve().parents[2]
    / "benchmarks/results/cc-cupti-attribution-230ao-20261019"
)


def published() -> tuple[dict, dict]:
    capsule = json.loads(gzip.decompress((BUNDLE / "campaign.json.gz").read_bytes()))
    oracle_bytes = gzip.decompress((BUNDLE / "oracle.json.gz").read_bytes())
    assert hashlib.sha256(oracle_bytes).hexdigest() == ORACLE_SHA
    return capsule, json.loads(oracle_bytes)


@pytest.mark.skipif(
    sys.platform != "linux", reason="actual opened regular nofollow/nonblock input"
)
@pytest.mark.parametrize(
    "corruption", ["trailing_member", "expansion_bomb", "symlink", "fifo"]
)
def test_compressed_input_remains_bounded_and_regular(
    tmp_path: Path, corruption: str
) -> None:
    import os

    path = tmp_path / "capsule.json.gz"
    if corruption == "trailing_member":
        path.write_bytes(gzip.compress(b"{}") + gzip.compress(b"{}"))
    elif corruption == "expansion_bomb":
        path.write_bytes(
            gzip.compress(json.dumps({"blob": "x" * (2 * 1024 * 1024)}).encode())
        )
    elif corruption == "symlink":
        path.symlink_to(BUNDLE / "campaign.json.gz")
    else:
        os.mkfifo(path)
    with pytest.raises(InvalidTrace):
        compressed_json(path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_compressed_input_rejects_nonfinite_nested_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    from benchmarks import cc_cupti_capsule as module

    raw = gzip.compress(json.dumps({"metadata": {"value": value}}).encode())
    monkeypatch.setattr(module, "closed_bytes", lambda _: raw)
    with pytest.raises(ValueError):
        module.compressed_json(tmp_path / "capsule.json.gz")
