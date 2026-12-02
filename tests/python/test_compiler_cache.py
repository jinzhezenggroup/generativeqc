"""Runtime C++/CUDA compilers must use one verified compiler cache."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from generativeqc_compiler.common import compiler_cache, cpp_adapter, cuda_adapter
from generativeqc_compiler.common.compiler_cache import CompilerCacheLauncher
from generativeqc_compiler.common.compiler_process import CompileResult
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info


@pytest.fixture(autouse=True)
def _clear_cache_resolution() -> Any:
    compiler_cache._resolve_compiler_cache.cache_clear()
    yield
    compiler_cache._resolve_compiler_cache.cache_clear()


def test_compiler_cache_prefers_verified_sccache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes: list[list[str]] = []

    def which(name: str, *, path: str) -> str | None:
        assert path == "/test/bin"
        return f"/test/bin/{name}"

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        probes.append(command)
        return subprocess.CompletedProcess(command, 0, "sccache 0.16.0\n", "")

    monkeypatch.setenv("PATH", "/test/bin")
    monkeypatch.setattr(compiler_cache.shutil, "which", which)
    monkeypatch.setattr(compiler_cache.subprocess, "run", run)

    launcher = compiler_cache.resolve_compiler_cache()
    assert launcher.name == "sccache"
    assert launcher.path == Path("/test/bin/sccache").absolute()
    assert launcher.version == "sccache 0.16.0"
    assert launcher.wrap(["nvcc", "-c", "x.cu"]) == [
        str(launcher.path),
        "nvcc",
        "-c",
        "x.cu",
    ]
    assert probes == [[str(launcher.path), "--version"]]


def test_compiler_cache_falls_back_to_verified_ccache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes: list[list[str]] = []

    def which(name: str, *, path: str) -> str | None:
        assert path == "/test/bin"
        return f"/test/bin/{name}"

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        probes.append(command)
        if command[0].endswith("/sccache"):
            return subprocess.CompletedProcess(command, 1, "", "broken sccache")
        return subprocess.CompletedProcess(command, 0, "ccache version 4.12\n", "")

    monkeypatch.setenv("PATH", "/test/bin")
    monkeypatch.setattr(compiler_cache.shutil, "which", which)
    monkeypatch.setattr(compiler_cache.subprocess, "run", run)

    launcher = compiler_cache.resolve_compiler_cache()
    assert launcher.name == "ccache"
    assert launcher.path == Path("/test/bin/ccache").absolute()
    assert probes == [
        [str(Path("/test/bin/sccache").absolute()), "--version"],
        [str(launcher.path), "--version"],
    ]


def test_exact_compiler_cache_path_is_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes: list[list[str]] = []

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        probes.append(command)
        return subprocess.CompletedProcess(command, 0, "ccache version 4.14\n", "")

    monkeypatch.setattr(compiler_cache.subprocess, "run", run)
    launcher = compiler_cache.verify_compiler_cache(Path("/cmake/bin/ccache"))
    assert launcher == CompilerCacheLauncher(
        Path("/cmake/bin/ccache").absolute(), "ccache", "ccache version 4.14"
    )
    assert probes == [[str(launcher.path), "--version"]]


def test_explicit_launcher_bypasses_automatic_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = CompilerCacheLauncher(
        Path("/cmake/bin/ccache"), "ccache", "ccache version 4.14"
    )
    launched: list[list[str]] = []
    monkeypatch.setattr(
        compiler_cache,
        "resolve_compiler_cache",
        lambda timeout: pytest.fail(
            "explicit launcher must bypass automatic selection"
        ),
    )
    monkeypatch.setattr(
        compiler_cache,
        "run_compiler",
        lambda command, timeout, *, label: (
            launched.append(command) or CompileResult(0, False, 0.01, "", "")
        ),
    )
    result = compiler_cache.run_cached_compiler(
        ["nvcc", "-c", "x.cu"], 10, label="NVCC", launcher=launcher
    )
    assert result.returncode == 0
    assert launched == [[str(launcher.path), "nvcc", "-c", "x.cu"]]


def test_probe_timeout_preserves_bounded_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes: list[str] = []
    monkeypatch.setattr(
        compiler_cache.shutil,
        "which",
        lambda name, *, path: f"/test/bin/{name}",
    )

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        probes.append(Path(command[0]).name)
        if Path(command[0]).name == "sccache":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, "ccache version 4.14\n", "")

    monkeypatch.setattr(compiler_cache.subprocess, "run", run)
    launcher = compiler_cache.resolve_compiler_cache(120)
    assert launcher.name == "ccache"
    assert probes == ["sccache", "ccache"]


def test_compiler_cache_rejects_uncached_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "/test/bin")
    monkeypatch.setattr(compiler_cache.shutil, "which", lambda _name, *, path: None)
    with pytest.raises(RuntimeError, match="python -m pip install sccache"):
        compiler_cache.cached_compiler_command(["c++", "-c", "x.cpp"])


def test_cpu_and_cuda_adapters_wrap_cache_miss_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    launched: list[list[str]] = []

    def compile_run(
        command: list[str], timeout: float, *, label: str, **kwargs: Any
    ) -> CompileResult:
        assert timeout > 0 and label in {"C++", "NVCC"}
        launched.append(command)
        Path(command[command.index("-o") + 1]).touch()
        return CompileResult(0, False, 0.01, "", "")

    monkeypatch.setattr(
        cpp_adapter,
        "resolve_compiler_cache",
        lambda _: CompilerCacheLauncher(Path("ccache"), "ccache", "test"),
    )
    monkeypatch.setattr(cpp_adapter, "run_cached_compiler", compile_run)
    cpu = CppCompilerAdapter(Path(sys.executable))
    cpu.compile_shared(tmp_path / "x.cpp", tmp_path / "x.so")
    assert launched[-1][0] == str(cpu.cxx)

    monkeypatch.setattr(cuda_adapter, "run_cached_compiler", compile_run)
    cuda = CudaCompilerAdapter(Path("/opt/cuda/bin/nvcc"), cuda_target_info("sm_120"))
    cuda.compile(tmp_path / "x.cu", tmp_path / "x.o")
    assert launched[-1][0] == str(cuda.nvcc)
    assert "-c" in launched[-1]
    cuda.compile_shared(tmp_path / "x.cu", tmp_path / "x.so")
    assert "--shared" in launched[-1]
    cuda.link_shared_objects([tmp_path / "x.o"], tmp_path / "x.so")
    assert "--shared" in launched[-1]
    result = cuda.link(tmp_path / "driver.cu", [], tmp_path / "driver")
    assert launched[-1][0] == str(cuda.nvcc)
    assert result.returncode == 0


def test_older_sccache_falls_back_before_starting_an_unowned_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        compiler_cache.shutil, "which", lambda name, *, path: f"/bin/{name}"
    )
    monkeypatch.setattr(
        compiler_cache.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command,
            0,
            "sccache 0.10.0" if "sccache" in command[0] else "ccache 4.14.1",
            "",
        ),
    )
    assert compiler_cache.resolve_compiler_cache().name == "ccache"


def test_discovery_timeout_consumes_compilation_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    monkeypatch.setattr(
        compiler_cache.shutil, "which", lambda name, *, path: f"/bin/{name}"
    )

    def stalled(command: list[str], **kwargs: Any) -> Any:
        time.sleep(kwargs["timeout"])
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(compiler_cache.subprocess, "run", stalled)
    result = compiler_cache.run_cached_compiler(
        ["c++", "-c", "x.cpp"], 0.05, label="probe"
    )
    assert result.timed_out and result.returncode == 124
    assert result.duration_seconds < 0.5


def test_cuda_adapter_link_forwards_explicit_compiler_cache_launcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    launcher = CompilerCacheLauncher(
        Path("/cmake/bin/ccache"), "ccache", "ccache version 4.14"
    )
    seen: list[tuple[list[str], float, str, CompilerCacheLauncher | None]] = []

    def fake_run(
        command: list[str],
        timeout: float,
        *,
        label: str,
        launcher: CompilerCacheLauncher | None = None,
    ) -> CompileResult:
        seen.append((command, timeout, label, launcher))
        return CompileResult(0, False, 0.01, "", "")

    monkeypatch.setattr(cuda_adapter, "run_cached_compiler", fake_run)
    adapter = CudaCompilerAdapter(
        Path("/opt/cuda/bin/nvcc"),
        cuda_target_info("sm_120"),
        compiler_cache_launcher=launcher,
    )
    completed = adapter.link(
        tmp_path / "driver.cu",
        [tmp_path / "kernel.o"],
        tmp_path / "driver",
        timeout=45.0,
    )
    assert completed.returncode == 0
    assert len(seen) == 1
    assert seen[0][1] == 45.0
    assert seen[0][2] == "NVCC"
    assert seen[0][3] is launcher


def test_sccache_slot_and_array_api_cache_ignore_empty_or_relative_xdg_cache_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    from generativeqc.experimental._array_api_execution import _Executor
    from generativeqc_compiler.tensor import cpu as tensor_cpu

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("GENERATIVEQC_JIT_SCCACHE_ROOT", raising=False)
    monkeypatch.setattr(compiler_cache, "_shared_sccache_disk_roots", lambda: ())

    for raw in ("", "relative/xdg"):
        monkeypatch.setenv("XDG_CACHE_HOME", raw)
        with compiler_cache._sccache_slot(time.monotonic() + 5.0) as (slot, _fd):
            assert (
                slot.parent
                == (fake_home / ".cache" / "generativeqc" / "sccache-jit").resolve()
            )

    abs_xdg = tmp_path / "abs-xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(abs_xdg))
    with compiler_cache._sccache_slot(time.monotonic() + 5.0) as (slot, _fd):
        assert slot.parent == (abs_xdg / "generativeqc" / "sccache-jit").resolve()

    captured_caches: list[Path] = []
    monkeypatch.setattr(
        tensor_cpu,
        "NativeTensorProgram",
        lambda program, **kwargs: captured_caches.append(kwargs["cache"]) or object(),
    )
    executor = _Executor("cpu", {})
    for raw, expected_base in (
        ("", fake_home / ".cache"),
        ("relative/xdg", fake_home / ".cache"),
        (str(abs_xdg), abs_xdg),
    ):
        monkeypatch.setenv("XDG_CACHE_HOME", raw)
        executor._build(object())
        assert (
            captured_caches[-1] == expected_base / "generativeqc" / "array-api" / "cpu"
        )
