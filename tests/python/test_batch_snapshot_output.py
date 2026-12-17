"""Reject retained-tree output before importing the local client."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from benchmarks import qualify_residency_batch as runner


def test_retained_output_is_rejected_before_loading_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = (
        Path(runner.__file__).resolve().parent / "results/batch-parse-guard.json"
    )
    previous = destination.read_bytes() if destination.exists() else None

    def guarded_import(name: str) -> None:
        pytest.fail("retained output reached client import")

    monkeypatch.setattr(runner, "import_module", guarded_import)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qualify_residency_batch",
            "--no-env-file",
            "--account",
            "unused",
            "--client-factory",
            "fixture_client:make_client",
            "--workspace",
            "unused",
            "--job",
            "unused",
            "--python",
            "/usr/bin/python",
            "--output",
            str(destination),
        ],
    )
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert (destination.read_bytes() if destination.exists() else None) == previous


def test_local_client_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    calls = []

    def make_client(*, account: str) -> nullcontext:
        calls.append(account)
        return nullcontext(object())

    def load(name: str) -> SimpleNamespace:
        assert name == "fixture_client"
        return SimpleNamespace(make_client=make_client)

    monkeypatch.setattr(runner, "import_module", load)
    monkeypatch.setattr(runner, "snapshot", lambda *_: {"value": "synthetic-private"})
    output = tmp_path / "observation.json"
    args = [
        "qualify_residency_batch",
        "--no-env-file",
        "--account",
        "unused",
        "--client-factory",
        "fixture_client:make_client",
        "--workspace",
        "unused",
        "--job",
        "unused",
        "--python",
        "/synthetic/python",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", args)
    runner.main()
    assert calls == ["unused"]
    assert "synthetic-private" in output.read_text()
    assert "synthetic-private" not in capsys.readouterr().out
