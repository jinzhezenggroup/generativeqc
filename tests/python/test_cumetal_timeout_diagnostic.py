"""A live timeout observation must not weaken scientific endpoint acceptance."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/diagnose_cumetal_timeout.py"
RUNNER = ROOT / ".github/scripts/run_cumetal_cuda_pytests.py"
WORKFLOW = ROOT / ".github/workflows/cumetal-cuda.yml"


def _diagnostic() -> dict:
    return runpy.run_path(str(SCRIPT), run_name="cumetal_timeout_test")


@pytest.mark.parametrize("timeout", (False, True))
def test_live_native_output_survives_diagnostic_process_exit(
    tmp_path: Path, timeout: bool
) -> None:
    observe = _diagnostic()["observe"]
    monotonic = observe.__globals__["time"].monotonic
    command = [
        sys.executable,
        "-c",
        (
            "import os, time; os.write(2, b'[cumetal-reg] emit kernel fixture\\n'); "
            f"time.sleep({30 if timeout else 0})"
        ),
    ]
    result = observe(command, tmp_path, dict(os.environ), monotonic() + 1.5)
    assert result["timed_out"] == timeout
    assert (result["returncode"] < 0) if timeout else (result["returncode"] == 0)
    log = (tmp_path / "endpoint-live.txt").read_text()
    assert "t+" in log
    assert "[cumetal-reg] emit kernel fixture" in log
    assert "cannot qualify" in result["note"]
    assert (tmp_path / "process-00.txt").exists()


@pytest.mark.parametrize("modified_provider", (False, True))
def test_diagnostic_reuses_cache_and_exact_contract_without_qualifying_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, modified_provider: bool
) -> None:
    diagnose = _diagnostic()["diagnose"]
    cache = tmp_path / "gate-cache/registration-jit"
    cache.mkdir(parents=True)
    cached = cache / "existing.metallib"
    cached.write_bytes(b"pre-existing cache content")
    library = tmp_path / "library"
    library.write_bytes(b"fixture native library")
    compiler = tmp_path / "bin/cumetalc"
    compiler.parent.mkdir()
    compiler.write_bytes(b"fixture compiler")
    env = {
        "CUMETAL_PREFIX": str(tmp_path),
        "CUMETAL_SOURCE": str(tmp_path / "source"),
        "CUMETAL_COMMIT": "fixture-pin",
        "CUMETAL_PTX_BACKEND": "cumetal-ir",
        "CUMETAL_FP64_MODE": "fast48",
        "CUMETAL_CACHE_DIR": str(cache.parent),
        "GENERATIVEQC_LIBRARY": str(library),
    }
    calls = []

    def git(command: list, **kwargs: object) -> subprocess.CompletedProcess:
        assert command[0] == "git"
        return subprocess.CompletedProcess(
            command,
            0,
            "fixture-pin\n"
            if "HEAD" in command
            else " M source"
            if modified_provider
            else "",
        )

    def observe(command: list, output: Path, child_env: dict, deadline: float) -> dict:
        calls.append(command)
        assert child_env["CUMETAL_CACHE_DIR"] == env["CUMETAL_CACHE_DIR"]
        assert child_env["CUMETAL_PTX_BACKEND"] == "cumetal-ir"
        assert child_env["CUMETAL_FP64_MODE"] == "fast48"
        assert child_env["CUMETAL_DEBUG_REGISTRATION"] == "1"
        assert child_env["CUMETAL_DIAGNOSTIC_PHASES"] == "1"
        assert "-s" in command and "-u" in command
        assert str(output / "diagnostic-only.xml") in command[-1]
        (cache / "new.metallib").write_bytes(b"new cache entry")
        return {"returncode": 0, "timed_out": False}

    monkeypatch.setattr(diagnose.__globals__["platform"], "platform", lambda: "fixture")
    monkeypatch.setattr(subprocess, "run", git)
    monkeypatch.setitem(diagnose.__globals__, "observe", observe)
    output = tmp_path / "evidence"
    assert diagnose(output, env) == int(modified_provider)
    report = json.loads((output / "diagnostic.json").read_text())
    assert "not QC acceptance" in report["purpose"]
    assert "partially warmed" in report["purpose"]
    assert len(report["cache_before"]) == 1
    assert cached.read_bytes() == b"pre-existing cache content"
    if not modified_provider:
        assert len(calls) == 1
        assert len(report["cache_after"]) == 2
        assert report["cache_before"][0] == report["cache_after"][0]
    else:
        assert calls == []


def test_diagnostic_refuses_stale_evidence(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        _diagnostic()["diagnose"](tmp_path, {})


@pytest.mark.parametrize("timeout", (False, True))
def test_required_gate_reports_timeout_or_child_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    timeout: bool,
) -> None:
    runner = runpy.run_path(str(RUNNER), run_name="cumetal_gate_test")
    main = runner["main"]
    runtime = main.__globals__
    monkeypatch.setitem(runtime, "MODE", "gate")
    nodeid = runner["GATE_NODEIDS"][0]
    monkeypatch.setitem(runtime, "selected_nodeids", lambda: [nodeid])
    monkeypatch.setitem(runtime, "Path", lambda _: tmp_path / "endpoint.xml")
    monkeypatch.setitem(runtime, "stream_process", lambda *_: (1, "", timeout))
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert f"{'TIMEOUT' if timeout else 'FAILED'}: {nodeid}" in capsys.readouterr().err


def test_master_cache_saves_remain_read_only_on_merge_groups_and_precede_gate() -> None:
    workflow = WORKFLOW.read_text()
    for name, restore, predecessor in (
        ("Save CuMetal compiler cache", "cumetal_ccache", "Build pinned CuMetal"),
        (
            "Save CuMetal toolchain",
            "cache-cumetal",
            "Generate a CMake CUDA toolkit backed by CuMetal",
        ),
        (
            "Save GenerativeQC ccache",
            "generativeqc_ccache",
            "Build CUDA runtime test target",
        ),
    ):
        step = workflow.split(f"- name: {name}", 1)[1].split("\n      - name:", 1)[0]
        assert "github.event_name != 'merge_group'" in step
        assert "always()" not in step and "failure()" not in step
        assert "uses: actions/cache/save@" in step
        assert f"steps.{restore}.outputs.cache-primary-key" in step
        assert workflow.index(f"- name: {predecessor}") < workflow.index(
            f"- name: {name}"
        )
        assert workflow.index(f"- name: {name}") < workflow.index(
            "- name: Run bounded CuMetal QC endpoint gate"
        )
    assert "uses: actions/cache@" not in workflow
    # Master push triggers remain path-filtered to native/CuMetal inputs so
    # non-native merges do not consume macOS runners while merge_group caches stay warm.
    push_block = workflow.split("\n  push:\n", 1)[1].split("\n  pull_request:\n", 1)[0]
    assert "branches: [master]" in push_block
    assert "paths:" in push_block
    assert "\n  cumetal-benchmark:" not in workflow
    # Cache snapshots still cannot publish to merge-group refs. Stale PR
    # revisions can now be cancelled while queue/manual jobs run to completion.
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in workflow
