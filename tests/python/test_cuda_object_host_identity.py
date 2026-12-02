"""Object-cache identity resolves the same host command accepted by NVCC."""

import shutil
from pathlib import Path

import pytest
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.common.native_runtime import _cuda_host_identity
from generativeqc_compiler.common.provenance import file_hash


@pytest.mark.parametrize("spelling", ("name", "absolute"))
def test_host_compiler_command_is_resolved_before_hashing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spelling: str
) -> None:
    executable = shutil.which("gcc")
    if executable is None:
        pytest.skip("GCC is required for this host identity test")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVCC_CCBIN", "gcc" if spelling == "name" else executable)
    adapter = CudaCompilerAdapter(Path("/unused/nvcc"), cuda_target_info("sm_120"))
    selected, identity = _cuda_host_identity(adapter)
    assert selected == Path(executable).resolve()
    assert identity["host_compiler"] == file_hash(Path(executable).resolve())
    assert identity["host_version"]


def test_compile_runtime_resolves_bare_nvcc_ccbin_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from generativeqc_compiler.common import native_runtime
    from generativeqc_compiler.common.compiler_process import CompileResult

    executable = shutil.which("gcc")
    if executable is None:
        pytest.skip("GCC is required for this host identity test")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "kernel.cu"
    source.write_text('extern "C" int kernel() { return 1; }\n')
    monkeypatch.setattr(
        native_runtime,
        "toolchain_identity",
        lambda _nvcc: {"nvcc": "test-nvcc", "ptxas": "test-ptxas"},
    )

    def fake_compile_shared(
        self: CudaCompilerAdapter,
        _source: Path,
        output: Path,
        **_kwargs: object,
    ) -> CompileResult:
        output.write_bytes(b"synthetic-cuda-shared-library")
        return CompileResult(0, False, 0.01, "", "")

    monkeypatch.setattr(CudaCompilerAdapter, "compile_shared", fake_compile_shared)
    adapter = CudaCompilerAdapter(Path("/unused/nvcc"), cuda_target_info("sm_120"))

    monkeypatch.setenv("NVCC_CCBIN", "gcc")
    by_name = native_runtime.compile_runtime(adapter, tmp_path / "cache-name", source)
    monkeypatch.setenv("NVCC_CCBIN", executable)
    by_abs = native_runtime.compile_runtime(adapter, tmp_path / "cache-abs", source)

    expected_hash = file_hash(Path(executable).resolve())
    assert by_name.metadata["identity"]["host_compiler"] == expected_hash
    assert by_abs.metadata["identity"]["host_compiler"] == expected_hash
    assert (
        by_name.metadata["identity"]["host_version"]
        == by_abs.metadata["identity"]["host_version"]
    )

    monkeypatch.setenv("NVCC_CCBIN", "generativeqc-nonexistent-host-compiler")
    with pytest.raises(RuntimeError, match="CUDA host compiler not found"):
        native_runtime.compile_runtime(adapter, tmp_path / "cache-missing", source)
