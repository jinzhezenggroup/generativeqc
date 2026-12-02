"""Incremental capture must preserve superseded and incomplete CPU attempts."""

from __future__ import annotations

import json
import lzma
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

RESULTS = Path(__file__).resolve().parents[2] / "benchmarks" / "results"
ARCHIVE = "superseded-cpu-receipts.json.xz"
ENVIRONMENT = {"software": "reference", "threads": 8}


@pytest.fixture
def capture_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModuleType, ModuleType]:
    """Use the published packer and baseline receipt encoder in scratch space."""
    monkeypatch.syspath_prepend(str(RESULTS / "ccsdt-rese-20261125"))

    def load(name: str, path: Path) -> ModuleType:
        spec = spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    addendum = load(
        "replay_addendum",
        RESULTS / "ccsdt-rese-addendum-20261126" / "replay_addendum.py",
    )
    monkeypatch.setattr(addendum, "ROOT", tmp_path)
    return addendum, load("replay", RESULTS / "ccsdt-rese-20261125" / "replay.py")


def raw_attempt(root: Path, name: str, *, threads: int = 8) -> Path:
    raw = root / name / "raw"
    raw.mkdir(parents=True)
    (raw / "provenance.json").write_text(
        json.dumps({**ENVIRONMENT, "threads": threads}), encoding="utf-8"
    )
    return raw


def test_incremental_capture_keeps_empty_and_failed_attempts(
    tmp_path: Path, capture_modules: tuple[ModuleType, ModuleType]
) -> None:
    addendum, replay = capture_modules
    empty = raw_attempt(tmp_path, "empty")
    failed = raw_attempt(tmp_path, "failed")
    case = failed / "molecule"
    case.mkdir()
    partial = b'{"displacement": 2, "energy": -3.125, "status": "timeout"}\n'
    (case / "progress.jsonl").write_bytes(partial)

    addendum.capture_superseded_cpu([empty], replay)
    addendum.capture_superseded_cpu([failed], replay)

    archive = tmp_path / ARCHIVE
    contents = archive.read_bytes()
    assert json.loads(lzma.decompress(contents)) == {
        "provenance": ENVIRONMENT,
        "runs": {
            "empty": {},
            "failed": {
                "molecule": {
                    "progress.jsonl": {
                        "original_sha256": sha256(partial).hexdigest(),
                        "sha256": sha256(partial).hexdigest(),
                        "utf8": partial.decode(),
                    }
                }
            },
        },
    }
    addendum.capture_superseded_cpu([empty], replay)
    assert archive.read_bytes() == contents


@pytest.mark.parametrize("conflict", ["environment", "run"])
def test_rejected_batch_does_not_change_existing_archive(
    tmp_path: Path, capture_modules: tuple[ModuleType, ModuleType], conflict: str
) -> None:
    addendum, replay = capture_modules
    original = raw_attempt(tmp_path, "empty")
    addendum.capture_superseded_cpu([original], replay)
    archive = tmp_path / ARCHIVE
    contents = archive.read_bytes()

    new = raw_attempt(tmp_path, "new")
    if conflict == "environment":
        conflicting = raw_attempt(tmp_path, "other-environment", threads=40)
        message = "environment differs"
    else:
        conflicting = raw_attempt(tmp_path / "retry", "empty")
        (conflicting / "molecule").mkdir()
        message = "conflicting receipts"
    with pytest.raises(ValueError, match=message):
        addendum.capture_superseded_cpu([new, conflicting], replay)
    assert archive.read_bytes() == contents
