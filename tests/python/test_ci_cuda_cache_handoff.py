"""Disjoint fast/release CUDA caches run in parallel without cross-job handoff."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github/workflows/ci.yml").read_text()


def _job(workflow: str, name: str) -> str:
    return re.split(
        r"\n  [A-Za-z0-9_-]+:\n",
        workflow.split(f"\n  {name}:\n", 1)[1],
        maxsplit=1,
    )[0]


def _step(job: str, name: str) -> str:
    return job.split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]


def _field(section: str, key: str) -> str:
    match = re.search(rf"^\s*{re.escape(key)}: (.+)$", section, re.MULTILINE)
    assert match, f"Missing {key}"
    return match[1]


def _assert_disjoint_parallel_caches(workflow: str) -> None:
    fast = _job(workflow, "cuda-compile")
    cli = _job(workflow, "native-cli-artifact")
    release = _job(workflow, "native-cli-release")
    prerequisite = _step(fast, "Compile production CUDA prerequisite archive")
    compile_step = _step(fast, "Compile production CUDA and runtime CTest")
    cli_build = _step(cli, "Build monolithic C++ CUDA CLI (release or fast PR)")

    # Disjoint caches eliminate cross-job artifact handoff and fast seeding in CLI.
    assert "cuda-ccache-handoff" not in fast
    assert "cuda-ccache-handoff" not in cli
    assert "Seed fast CUDA CI objects in the shared cache" not in cli
    assert "needs: merge_queue_liveness" in fast
    assert "needs: merge_queue_liveness" in cli
    assert "needs: [cuda-compile, native-cli-artifact]" in release
    assert "needs.cuda-compile.result == 'success'" in release
    assert "needs.native-cli-artifact.result == 'success'" in release

    # Fast and release producers use disjoint 3G zstd-level-6 caches and install nvprune.
    for job in (fast, cli):
        assert "CCACHE_MAXSIZE: 3G" in job
        assert 'CCACHE_COMPRESSIONLEVEL: "6"' in job
        assert "cuda-nvprune-12-9" in job
        assert "/usr/local/cuda-12.9/bin/nvprune --version" in job

    assert "ccache-linux-cuda-fast-v1-12.9-sm120-" in fast
    assert "cuda-ccache-fast-master-12.9-sm120-v1" in fast
    assert "steps.cli_scope.outputs.tier == 'fast' && 'fast' || 'release'" in cli
    assert "cuda-ccache-master-12.9-sm120-v3" in cli

    for step in (prerequisite, compile_step, cli_build):
        assert 'CCACHE_NORESHARE: "true"' in step
        assert "continue-on-error" not in step
        for forbidden in ("CCACHE_SLOPPINESS", "CCACHE_REMOTE_ONLY", "CCACHE_RESHARE:"):
            assert forbidden not in step


def test_disjoint_parallel_cuda_caches_preserve_isolation_and_release_gates() -> None:
    _assert_disjoint_parallel_caches(WORKFLOW)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("CCACHE_MAXSIZE: 3G", "CCACHE_MAXSIZE: 5G"),
        ('CCACHE_COMPRESSIONLEVEL: "6"', 'CCACHE_COMPRESSIONLEVEL: "1"'),
        ("cuda-nvprune-12-9", "cuda-nvcc-12-9"),
        ("needs: [cuda-compile, native-cli-artifact]", "needs: native-cli-artifact"),
        ('CCACHE_NORESHARE: "true"', 'CCACHE_RESHARE: "true"'),
    ],
    ids=["cache-cap", "compression", "nvprune", "release-gate", "no-reshare"],
)
def test_disjoint_cuda_cache_controls_reject_regressions(
    before: str, after: str
) -> None:
    assert before in WORKFLOW
    with pytest.raises(AssertionError):
        _assert_disjoint_parallel_caches(WORKFLOW.replace(before, after))


def test_real_cache_delta_reuses_only_matching_inputs_and_stays_read_only(
    tmp_path: Path,
) -> None:
    ccache = shutil.which("ccache")
    compiler = shutil.which("g++")
    if not ccache or not compiler:
        pytest.skip("ccache and g++ are required for the file-backend contract")
    subprocess.run([ccache, "--version"], check=True, capture_output=True, timeout=5)
    config = tmp_path / "ccache.conf"
    config.write_text("")
    source = tmp_path / "fixture.cpp"
    header = tmp_path / "value.hpp"
    source.write_text('#include "value.hpp"\nint value(){return VALUE;}\n')
    header.write_text("#define VALUE 7\n")
    delta = tmp_path / "delta"
    baseline = {k: v for k, v in os.environ.items() if not k.startswith("CCACHE_")}
    baseline.update(CCACHE_CONFIGPATH=str(config), CCACHE_MAXSIZE="16MiB")
    wrappers = []
    for index in range(2):
        wrapper = tmp_path / f"compiler-{index}" / "g++"
        wrapper.parent.mkdir()
        wrapper.write_text(
            f'#!/bin/sh\n# compiler identity {"x" * index}\nexec "{compiler}" "$@"\n'
        )
        wrapper.chmod(0o755)
        wrappers.append(wrapper)

    def compile_one(
        cache: str,
        remote: str,
        *,
        opt: str = "-O2",
        provider: str = "0",
        executable: Path = wrappers[0],
    ) -> dict[str, int]:
        env = {
            **baseline,
            "CCACHE_DIR": str(tmp_path / cache),
            "CCACHE_REMOTE_STORAGE": remote,
            "CCACHE_NORESHARE": "true",
        }
        subprocess.run(
            [
                ccache,
                str(executable),
                opt,
                f"-DUNUSED_PROVIDER={provider}",
                "-c",
                str(source),
                "-o",
                str(tmp_path / "fixture.o"),
            ],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            timeout=10,
        )
        result = subprocess.run(
            [ccache, "--print-stats", "--format=json"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return json.loads(result.stdout)

    # An existing local hit must not copy the restored snapshot into the delta.
    assert compile_one("warm", "")["cache_miss"] == 1
    assert compile_one("warm", delta.as_uri())["direct_cache_hit"] == 1
    assert not list(delta.rglob("*"))
    # A new compilation writes through to a separate file backend.
    assert compile_one("producer", delta.as_uri())["cache_miss"] == 1

    def contents() -> dict[str, tuple[str, int]]:
        return {
            str(p.relative_to(delta)): (
                hashlib.sha256(p.read_bytes()).hexdigest(),
                p.stat().st_mtime_ns,
            )
            for p in delta.rglob("*")
            if p.is_file()
        }

    original = contents()
    assert original
    readonly = delta.as_uri() + " read-only"
    reused = compile_one("consumer", readonly, provider="1")
    assert reused["remote_storage_hit"] >= 1 and reused["cache_miss"] == 0
    assert reused["preprocessed_cache_hit"] == 1
    # A remote hit is promoted locally for later producer builds/publication.
    assert compile_one("consumer", "", provider="1")["direct_cache_hit"] == 1
    assert compile_one("changed-flags", readonly, opt="-O0")["cache_miss"] == 1
    assert (
        compile_one("changed-compiler", readonly, executable=wrappers[1])["cache_miss"]
        == 1
    )
    header.write_text("#define VALUE 9\n")
    assert compile_one("changed-header", readonly)["cache_miss"] == 1
    assert contents() == original
    # Missing transport data is simply a miss; the compiler still produces output.
    missing = (tmp_path / "missing-delta").as_uri() + " read-only"
    assert compile_one("missing", missing)["cache_miss"] == 1
    assert (tmp_path / "fixture.o").is_file()
    # A broken secondary destination cannot turn valid compilation into a gate.
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("fixture")
    assert compile_one("unavailable-producer", blocked.as_uri())["cache_miss"] == 1
