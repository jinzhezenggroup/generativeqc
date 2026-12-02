"""CPU compilation shares native cache integrity and finite process semantics."""

import ctypes
import shutil
import sys
import typing
from pathlib import Path

import pytest
from generativeqc_compiler.common.compiler_process import run_compiler
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.native_runtime import (
    compile_cuda_object,
    compile_runtime,
    compile_runtime_bundle,
    link_cuda_objects,
    replay_cuda_object,
    replay_linked_cuda_runtime,
    replay_runtime_artifact,
    replay_runtime_bundle,
)


def test_cpu_cache_executes_exact_headers_and_flags_and_rejects_corruption(
    tmp_path: typing.Any,
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("native C++ compiler unavailable")
    compiler = CppCompilerAdapter(Path("c++"))
    header = tmp_path / "value.hpp"
    header.write_text("constexpr int value = 21;\n")
    source = tmp_path / "value.cpp"
    source.write_text(
        '#include "value.hpp"\n#ifndef SCALE\n#define SCALE 2\n#endif\nextern "C" int answer() { return value * SCALE; }\n'
    )
    cache = tmp_path / "cache"

    def build(**kwargs: typing.Any) -> typing.Any:
        artifact = compile_runtime(compiler, cache, source, headers=(header,), **kwargs)
        library = ctypes.CDLL(str(artifact.library))
        library.answer.restype = ctypes.c_int
        return artifact, library.answer()

    first, answer = build()
    assert answer == 42
    replay, answer = build()
    assert answer == 42 and replay == first
    header.write_text("constexpr int value = 7;\n")
    changed, answer = build()
    assert answer == 14 and changed.metadata["key"] != first.metadata["key"]
    flags, answer = build(options=("-ffp-contract=off", "-DSCALE=3"))
    assert answer == 21 and flags.metadata["key"] != changed.metadata["key"]
    # Metadata corruption must fail before loading a possibly wrong binary.
    metadata = flags.library.parent / "artifact.json"
    text = metadata.read_text().replace(flags.metadata["binary_sha256"], "0" * 64)
    metadata.write_text(text)
    with pytest.raises(ValueError, match="integrity"):
        compile_runtime(
            compiler,
            cache,
            source,
            headers=(header,),
            options=("-ffp-contract=off", "-DSCALE=3"),
        )


def test_cpu_bundle_compiles_multiple_translation_units_once(
    tmp_path: typing.Any,
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("native C++ compiler unavailable")
    compiler = CppCompilerAdapter(Path("c++"))
    first_source = tmp_path / "first.cpp"
    second_source = tmp_path / "second.cpp"
    first_source.write_text('extern "C" int first() { return 19; }\n')
    second_source.write_text('extern "C" int second() { return 23; }\n')
    cache = tmp_path / "cache"

    first = compile_runtime_bundle(compiler, cache, (first_source, second_source))
    library = ctypes.CDLL(str(first.library))
    library.first.restype = ctypes.c_int
    library.second.restype = ctypes.c_int
    assert library.first() + library.second() == 42
    assert first.metadata["source_count"] == 2

    replay = compile_runtime_bundle(compiler, cache, (first_source, second_source))
    assert replay.library == first.library

    second_source.write_text('extern "C" int second() { return 24; }\n')
    changed = compile_runtime_bundle(compiler, cache, (first_source, second_source))
    assert changed.metadata["key"] != first.metadata["key"]
    metadata = changed.library.parent / "artifact.json"
    text = metadata.read_text().replace(changed.metadata["binary_sha256"], "0" * 64)
    metadata.write_text(text)
    with pytest.raises(ValueError, match="integrity"):
        compile_runtime_bundle(compiler, cache, (first_source, second_source))

    with pytest.raises(ValueError, match="at least one source"):
        compile_runtime_bundle(compiler, cache, ())
    with pytest.raises(TypeError, match="CPU compiler"):
        compile_runtime_bundle(object(), cache, (first_source,))


def test_finite_compiler_process_reports_timeout_and_failure() -> None:
    failed = run_compiler(
        [sys.executable, "-c", "raise SystemExit(19)"], 10, label="probe"
    )
    assert failed.returncode == 19 and not failed.timed_out
    timed = run_compiler(
        [sys.executable, "-c", "import time; time.sleep(30)"], 0.05, label="probe"
    )
    assert timed.returncode == 124 and timed.timed_out
    assert "probe compilation timed out" in timed.stderr


def test_missing_requested_cpu_compiler_does_not_select_another_backend() -> None:
    with pytest.raises(ValueError, match=r"requested C\+\+ compiler"):
        CppCompilerAdapter(Path("generativeqc-no-such-cxx"))


def test_native_artifact_hit_does_not_resolve_a_compiler_cache(
    tmp_path: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("native C++ compiler unavailable")
    from generativeqc_compiler.common import compiler_cache

    compiler = CppCompilerAdapter(Path("c++"))
    source = tmp_path / "probe.cpp"
    source.write_text('extern "C" int answer() { return 42; }\n')
    artifact = compile_runtime(compiler, tmp_path / "cache", source)

    def unavailable(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise RuntimeError("compiler cache must not be resolved on an artifact hit")

    monkeypatch.setattr(compiler_cache, "resolve_compiler_cache", unavailable)
    replay = compile_runtime(compiler, tmp_path / "cache", source)
    assert replay == artifact


def test_replay_runtime_artifact_verifies_without_probing_compiler_or_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("native C++ compiler unavailable")
    import subprocess as sp

    from generativeqc_compiler.common import compiler_cache

    compiler = CppCompilerAdapter(Path("c++"))
    header = tmp_path / "coeff.hpp"
    header.write_text("constexpr int coeff = 6;\n")
    source = tmp_path / "kernel.cpp"
    source.write_text(
        '#include "coeff.hpp"\nextern "C" int answer() { return coeff * 7; }\n'
    )
    cache = tmp_path / "cache"
    target = compiler.target
    built = compile_runtime(compiler, cache, source, headers=(header,))

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("verified replay must not invoke any compiler or launcher")

    monkeypatch.setattr(sp, "run", forbidden)
    monkeypatch.setattr(sp, "check_output", forbidden)
    monkeypatch.setattr(compiler_cache, "resolve_compiler_cache", forbidden)

    # Indexed toolchain-free replay succeeds and loads the verified shared library.
    replayed = replay_runtime_artifact(
        cache,
        source,
        backend="cpu",
        target=target,
        headers=(header,),
    )
    assert replayed == built
    library = ctypes.CDLL(str(replayed.library))
    library.answer.restype = ctypes.c_int
    assert library.answer() == 42

    # Pinned expected_key and expected_toolchain both pass when matching.
    pinned = replay_runtime_artifact(
        cache,
        source,
        backend="cpu",
        target=target,
        headers=(header,),
        expected_key=built.metadata["key"],
        expected_toolchain=built.metadata["identity"]["compiler"],
    )
    assert pinned == built

    # Clean misses (different flags or header bytes) return None without compiling.
    assert (
        replay_runtime_artifact(
            cache,
            source,
            backend="cpu",
            target=target,
            headers=(header,),
            options=("-ffp-contract=off", "-DOTHER=1"),
        )
        is None
    )
    with pytest.raises(ValueError, match="toolchain identity mismatch"):
        replay_runtime_artifact(
            cache,
            source,
            backend="cpu",
            target=target,
            headers=(header,),
            expected_toolchain={"invocation": "other-cxx"},
        )

    # Modifying header while pinning the old key fails closed on semantic mismatch.
    header.write_text("constexpr int coeff = 9;\n")
    assert (
        replay_runtime_artifact(
            cache,
            source,
            backend="cpu",
            target=target,
            headers=(header,),
        )
        is None
    )
    with pytest.raises(ValueError, match="semantic identity mismatch"):
        replay_runtime_artifact(
            cache,
            source,
            backend="cpu",
            target=target,
            headers=(header,),
            expected_key=built.metadata["key"],
        )

    # Corrupting binary bytes in an unmapped copy fails closed on binary integrity.
    # (Avoid modifying an already-dlopen'd .so in place before interpreter exit.)
    header.write_text("constexpr int coeff = 6;\n")
    tampered_cache = tmp_path / "tampered-cache"
    shutil.copytree(cache, tampered_cache)
    tampered_so = tampered_cache / built.metadata["key"] / "runtime.so"
    tampered_so.write_bytes(tampered_so.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="binary integrity failure"):
        replay_runtime_artifact(
            tampered_cache,
            source,
            backend="cpu",
            target=target,
            headers=(header,),
        )


def test_replay_runtime_bundle_verifies_without_probing_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("native C++ compiler unavailable")
    import subprocess as sp

    compiler = CppCompilerAdapter(Path("c++"))
    target = compiler.target
    first = tmp_path / "a.cpp"
    second = tmp_path / "b.cpp"
    first.write_text('extern "C" int a() { return 11; }\n')
    second.write_text('extern "C" int b() { return 31; }\n')
    cache = tmp_path / "cache"
    built = compile_runtime_bundle(compiler, cache, (first, second))

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("bundle replay must not invoke any compiler subprocess")

    monkeypatch.setattr(sp, "run", forbidden)
    monkeypatch.setattr(sp, "check_output", forbidden)

    replayed = replay_runtime_bundle(cache, (first, second), target=target)
    assert replayed == built
    assert (
        replay_runtime_bundle(cache, (first, second), target=target, options=("-O2",))
        is None
    )


def test_replay_cuda_object_and_link_verifies_without_nvcc_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess as sp

    from generativeqc_compiler.common import native_runtime
    from generativeqc_compiler.common.compiler_process import CompileResult
    from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generativeqc_compiler.common.cuda_target import cuda_target_info

    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text("#!/bin/sh\n")
    target = cuda_target_info("sm_90")
    adapter = CudaCompilerAdapter(fake_nvcc, target)

    monkeypatch.setattr(
        native_runtime,
        "_cuda_host_identity",
        lambda _compiler: (
            tmp_path / "gcc",
            {"host_compiler": "a" * 64, "host_version": "gcc 11.4"},
        ),
    )
    monkeypatch.setattr(
        native_runtime,
        "toolchain_identity",
        lambda _nvcc: {"nvcc": "12.9", "ptxas": "12.9"},
    )

    def fake_compile(
        _self: CudaCompilerAdapter,
        source: Path,
        output: Path,
        *,
        options: typing.Any = (),
    ) -> CompileResult:
        output.write_bytes(b"ELF-FAKE-CUDA-OBJECT:" + source.read_bytes())
        return CompileResult(
            returncode=0,
            stdout="",
            stderr="",
            duration_seconds=0.01,
            timed_out=False,
        )

    def fake_link(
        _self: CudaCompilerAdapter,
        objects: typing.Any,
        output: Path,
        *,
        libraries: typing.Any = (),
        options: typing.Any = (),
    ) -> CompileResult:
        output.write_bytes(
            b"ELF-FAKE-CUDA-SO:" + b"|".join(p.read_bytes() for p in objects)
        )
        return CompileResult(
            returncode=0,
            stdout="",
            stderr="",
            duration_seconds=0.01,
            timed_out=False,
        )

    monkeypatch.setattr(CudaCompilerAdapter, "compile", fake_compile)
    monkeypatch.setattr(CudaCompilerAdapter, "link_shared_objects", fake_link)

    source = tmp_path / "unit.cu"
    source.write_text('extern "C" __global__ void k() {}\n')
    cache = tmp_path / "cuda-cache"
    obj = compile_cuda_object(adapter, cache, source, options=("--fmad=false",))
    linked = link_cuda_objects(adapter, cache, (obj,), libraries=("cublas",))

    # Block every compiler/toolchain discovery or subprocess helper during replay.
    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        raise AssertionError("CUDA replay must not probe NVCC, PTXAS, or host gcc")

    monkeypatch.setattr(native_runtime, "_cuda_host_identity", forbidden)
    monkeypatch.setattr(native_runtime, "toolchain_identity", forbidden)
    monkeypatch.setattr(sp, "run", forbidden)
    monkeypatch.setattr(sp, "check_output", forbidden)

    replayed_obj = replay_cuda_object(
        cache, source, target=target, options=("--fmad=false",)
    )
    assert replayed_obj == obj
    replayed_link = replay_linked_cuda_runtime(
        cache, (replayed_obj,), target=target, libraries=("cublas",)
    )
    assert replayed_link == linked

    # Different target architecture cleanly misses without touching any compiler.
    assert (
        replay_cuda_object(
            cache, source, target=cuda_target_info("sm_120"), options=("--fmad=false",)
        )
        is None
    )

    # Corrupting every replay index fails closed on both object and link replay.
    index_files = list((cache / ".replay-index").glob("*.json"))
    assert len(index_files) == 2
    for index_file in index_files:
        index_file.write_text('{"semantic_key": "bad", "artifact_key": "../escape"}')
    with pytest.raises(ValueError, match="replay index integrity failure"):
        replay_cuda_object(cache, source, target=target, options=("--fmad=false",))
    with pytest.raises(ValueError, match="replay index integrity failure"):
        replay_linked_cuda_runtime(
            cache, (replayed_obj,), target=target, libraries=("cublas",)
        )
