"""Python/native packaging regressions."""

import re
import shutil
import typing
from pathlib import Path

import pytest
from generativeqc import _cuda_runtime, _native


def test_installed_package_library_finds_wheel_layout(
    tmp_path: typing.Any, monkeypatch: typing.Any
) -> None:
    package = tmp_path / "generativeqc"
    library = package / "lib" / "libgenerativeqc.so"
    library.parent.mkdir(parents=True)
    library.touch()
    monkeypatch.setattr(_native, "PACKAGE_DIR", package)

    assert _native._installed_package_library() == library


def test_register_windows_dll_directory_deduplicates_per_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib_a = tmp_path / "bin" / "generativeqc.dll"
    lib_b = tmp_path / "bin" / "other.dll"
    lib_a.parent.mkdir()
    lib_a.write_bytes(b"")
    lib_b.write_bytes(b"")

    registered: list[str] = []

    def fake_add_dll_directory(path: str) -> object:
        registered.append(path)
        return object()

    monkeypatch.setattr(_native.os, "name", "nt")
    monkeypatch.setattr(
        _native.os, "add_dll_directory", fake_add_dll_directory, raising=False
    )
    monkeypatch.setattr(_native, "_WINDOWS_DLL_DIRECTORIES", {})

    _native._register_windows_dll_directory(lib_a)
    _native._register_windows_dll_directory(lib_a)
    _native._register_windows_dll_directory(lib_b)

    assert registered == [str(lib_a.parent.resolve())]
    assert set(_native._WINDOWS_DLL_DIRECTORIES) == {lib_a.parent.resolve()}


def test_native_candidates_prefer_override_then_bundled(
    tmp_path: typing.Any, monkeypatch: typing.Any
) -> None:
    explicit = tmp_path / "explicit" / "libgenerativeqc.so"
    explicit.parent.mkdir(parents=True)
    explicit.touch()
    package = tmp_path / "site" / "generativeqc"
    bundled = package / "lib" / "libgenerativeqc.so"
    bundled.parent.mkdir(parents=True)
    bundled.touch()
    monkeypatch.setenv("GENERATIVEQC_LIBRARY", str(explicit))
    monkeypatch.setattr(_native, "PACKAGE_DIR", package)

    assert list(_native._candidate_paths())[:2] == [explicit, bundled]


def test_native_explicit_library_skips_discovery_and_preserves_live_selection(
    tmp_path: Path, monkeypatch: typing.Any
) -> None:
    """Avoid unused scans without caching paths, handles or device profiles."""
    from unittest.mock import Mock

    from generativeqc import profiles

    explicit = tmp_path / "explicit.so"
    replacement = tmp_path / "replacement.so"
    bundled = tmp_path / "bundled.so"
    for path in (explicit, replacement, bundled):
        path.touch()
    loaded: list[Path] = []
    selections: list[int] = []

    def fake_cdll(path: str) -> Mock:
        loaded.append(Path(path))
        library = Mock()
        library.generativeqc_get_abi_version.return_value = _native.ABI_VERSION
        return library

    def select(library: Mock, device_id: int) -> tuple[Mock, dict]:
        selections.append(device_id)
        return library, {"device_id": device_id}

    def unexpected_discovery() -> Path:
        raise AssertionError("a usable explicit library must not scan the wheel")

    monkeypatch.setattr(_cuda_runtime, "preload_cuda_runtime_libraries", lambda: ())
    monkeypatch.setattr(_native.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(profiles, "select_library", select)
    monkeypatch.setattr(_native, "_installed_package_library", unexpected_discovery)
    monkeypatch.setenv("GENERATIVEQC_LIBRARY", str(explicit))
    first = _native.load_library(device="cuda", device_id=0)
    second = _native.load_library(device="cuda", device_id=1)
    assert first is not second
    assert first._generativeqc_profile_diagnostics == {"device_id": 0}
    assert second._generativeqc_profile_diagnostics == {"device_id": 1}
    monkeypatch.setenv("GENERATIVEQC_LIBRARY", str(replacement))
    _native.load_library()
    # A missing override must still discover the current installed fallback.
    replacement.unlink()
    monkeypatch.setattr(_native, "_installed_package_library", lambda: bundled)
    _native.load_library()
    assert loaded == [explicit, explicit, replacement, bundled]
    assert selections == [0, 1]


def test_cuda_runtime_search_finds_pypi_provider_dirs(
    tmp_path: typing.Any, monkeypatch: typing.Any
) -> None:
    site_packages = tmp_path / "site-packages"
    cublas = site_packages / "nvidia" / "cublas" / "lib"
    cusolver = site_packages / "nvidia" / "cusolver" / "lib"
    cublas.mkdir(parents=True)
    cusolver.mkdir(parents=True)

    monkeypatch.setattr(
        _cuda_runtime.site, "getsitepackages", lambda: [str(site_packages)]
    )
    monkeypatch.setattr(_cuda_runtime.site, "getusersitepackages", lambda: None)

    search_dirs = _cuda_runtime._runtime_search_dirs()
    assert cublas.resolve() in search_dirs
    assert cusolver.resolve() in search_dirs


@pytest.mark.parametrize("variable", ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"))
def test_cuda_runtime_search_honors_relocated_toolkits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    """User toolkits and loader paths precede bundled or system providers."""
    for name in (
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDAToolkit_ROOT",
        "CUDACXX",
        "GENERATIVEQC_NVCC",
    ):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "relocated toolkit"
    toolkit = root / "targets/aarch64-linux/lib"
    loader = tmp_path / "loader"
    prefix = tmp_path / "environment"
    for path in (toolkit, loader, prefix / "lib"):
        path.mkdir(parents=True)
    monkeypatch.setenv(variable, str(root))
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{loader}:{loader}:")
    monkeypatch.setattr(_cuda_runtime.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(_cuda_runtime.sys, "prefix", str(prefix))
    directories = _cuda_runtime._runtime_search_dirs()
    assert directories[:3] == [
        loader.resolve(),
        toolkit.resolve(),
        (prefix / "lib").resolve(),
    ]
    assert Path.cwd() not in directories


@pytest.mark.parametrize("variable", ("CUDACXX", "GENERATIVEQC_NVCC"))
def test_cuda_runtime_search_uses_selected_compiler_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    compiler = tmp_path / "toolkit/bin/nvcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    libraries = tmp_path / "toolkit/lib64"
    libraries.mkdir()
    monkeypatch.delenv("GENERATIVEQC_NVCC", raising=False)
    monkeypatch.delenv("CUDACXX", raising=False)
    monkeypatch.setenv(variable, str(compiler))
    assert libraries in _cuda_runtime._runtime_search_dirs()


def test_cuda_runtime_preload_uses_curated_sonames_not_driver(
    tmp_path: typing.Any, monkeypatch: typing.Any
) -> None:
    provider = tmp_path / "lib"
    provider.mkdir()
    sonames = [group[0] for group in _cuda_runtime._CUDA_RUNTIME_LIBRARY_GROUPS]
    for soname in sonames:
        (provider / soname).touch()

    loaded = []

    def fake_cdll(path: typing.Any, *, mode: typing.Any) -> typing.Any:
        loaded.append((Path(path).name, mode))
        return object()

    monkeypatch.setattr(_cuda_runtime, "_cuda_runtime_handles", {})
    monkeypatch.setattr(_cuda_runtime, "_runtime_search_dirs", lambda: [provider])
    monkeypatch.setattr(_cuda_runtime.ctypes, "CDLL", fake_cdll)

    assert _cuda_runtime.preload_cuda_runtime_libraries() == tuple(sonames)
    assert [name for name, _ in loaded] == sonames
    assert "libcuda.so.1" not in sonames

    def unexpected_discovery() -> list[Path]:
        raise AssertionError("retained providers must not trigger another scan")

    monkeypatch.setattr(_cuda_runtime, "_runtime_search_dirs", unexpected_discovery)
    assert _cuda_runtime.preload_cuda_runtime_libraries() == ()
    assert [name for name, _ in loaded] == sonames


def test_cuda_runtime_preload_retries_missing_groups(
    tmp_path: Path, monkeypatch: typing.Any
) -> None:
    """A failed or unavailable group must not turn into a cached discovery miss."""
    first, second = "libfirst.so", "libsecond.so"
    groups = ((first, "libfirst-alternative.so"), (second,))
    (tmp_path / first).touch()
    attempts = []
    scans = []
    broken = True

    def discover() -> list[Path]:
        scans.append(True)
        return [tmp_path]

    def fake_cdll(path: str, *, mode: int) -> object:
        attempts.append(Path(path).name)
        if Path(path).name == second and broken:
            raise OSError("provider cannot be loaded yet")
        return object()

    monkeypatch.setattr(_cuda_runtime, "_CUDA_RUNTIME_LIBRARY_GROUPS", groups)
    monkeypatch.setattr(_cuda_runtime, "_cuda_runtime_handles", {})
    monkeypatch.setattr(_cuda_runtime, "_runtime_search_dirs", discover)
    monkeypatch.setattr(_cuda_runtime.ctypes, "CDLL", fake_cdll)
    assert _cuda_runtime.preload_cuda_runtime_libraries() == (first,)
    assert _cuda_runtime.preload_cuda_runtime_libraries() == ()
    (tmp_path / second).touch()
    assert _cuda_runtime.preload_cuda_runtime_libraries() == ()
    broken = False
    assert _cuda_runtime.preload_cuda_runtime_libraries() == (second,)
    assert _cuda_runtime.preload_cuda_runtime_libraries() == ()
    assert len(scans) == 4
    assert attempts == [first, second, second]


def test_cuda_runtime_preload_is_noop_off_linux(monkeypatch: typing.Any) -> None:
    monkeypatch.setattr(_cuda_runtime.sys, "platform", "darwin")

    assert _cuda_runtime._runtime_search_dirs() == []
    assert _cuda_runtime.preload_cuda_runtime_libraries() == ()


def test_cuda_runtime_preload_falls_through_loader_errors(
    tmp_path: typing.Any, monkeypatch: typing.Any
) -> None:
    broken = tmp_path / "broken"
    working = tmp_path / "working"
    broken.mkdir()
    working.mkdir()
    soname = "libcudart.so.12"
    (broken / soname).touch()
    (working / soname).touch()
    attempts = []

    def fake_cdll(path: typing.Any, *, mode: typing.Any) -> typing.Any:
        attempts.append((Path(path), mode))
        if Path(path).parent == broken:
            raise OSError("broken provider")
        return object()

    monkeypatch.setattr(_cuda_runtime, "_CUDA_RUNTIME_LIBRARY_GROUPS", ((soname,),))
    monkeypatch.setattr(_cuda_runtime, "_cuda_runtime_handles", {})
    monkeypatch.setattr(
        _cuda_runtime, "_runtime_search_dirs", lambda: [broken, working]
    )
    monkeypatch.setattr(_cuda_runtime.ctypes, "CDLL", fake_cdll)

    assert _cuda_runtime.preload_cuda_runtime_libraries() == (soname,)
    assert [path.parent for path, _ in attempts] == [broken, working]
    assert _cuda_runtime.preload_cuda_runtime_libraries() == ()


def test_cuda_runtime_loader_install_is_idempotent() -> None:
    installed = _native.load_library
    _cuda_runtime.install_native_loader()

    assert _native.load_library is installed


def test_package_installs_cuda_runtime_wrapper() -> None:
    assert getattr(_native.load_library, "_generativeqc_cuda_runtime_loader", False)


def _compiler_wheel_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Materialize only the declared wheel inventory, without checkout fallback."""
    tomllib = pytest.importorskip("tomllib")
    from generative_compiler.common import paths as gc_paths
    from generativeqc_compiler.common import paths

    root = Path(__file__).resolve().parents[2]
    package = tmp_path / "generativeqc_compiler"
    shutil.copytree(root / "python/generativeqc_compiler", package)
    config = tomllib.loads((root / "pyproject.toml").read_text())
    for source, destination in config["tool"]["scikit-build"]["wheel"][
        "force-include"
    ].items():
        target = tmp_path / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        if (root / source).is_dir():
            shutil.copytree(root / source, target)
        else:
            shutil.copyfile(root / source, target)
    monkeypatch.setattr(paths, "PACKAGE", package)
    monkeypatch.setattr(gc_paths, "asset_path", paths.asset_path)
    return package / "assets"


def test_wheel_compiler_templates_include_local_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise JIT source preparation using only the declared wheel payload."""
    from generativeqc_compiler.dft.ao_cuda import emit_grid_source
    from generativeqc_compiler.tensor.cuda_execute import tensor_source_identity

    assets = _compiler_wheel_payload(tmp_path, monkeypatch)
    assert tensor_source_identity()
    headers = emit_grid_source()[2]
    assert all(header.is_file() and header.is_relative_to(assets) for header in headers)
    # Quoted native includes can resolve beside the template or through the
    # compiler's src/include roots; none may depend on a neighboring checkout.
    for source in (assets / "src").rglob("*"):
        if source.is_file():
            for name in re.findall(
                r'^#include "([^"]+)"', source.read_text(), re.MULTILINE
            ):
                assert any(
                    (base / name).is_file()
                    for base in (source.parent, assets / "src", assets / "include")
                ), (source, name)


@pytest.mark.parametrize("consumer", ("tensor", "xc"))
def test_wheel_resource_observation_edits_invalidate_jit_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str
) -> None:
    """Installed JIT artifacts must not reuse a stale transitive ledger input."""
    from generativeqc_compiler.tensor.cuda_execute import tensor_source_identity
    from generativeqc_compiler.xc import build_program, functional
    from generativeqc_compiler.xc.cuda_emit import emit_cuda

    assets = _compiler_wheel_payload(tmp_path, monkeypatch)
    program = build_program(functional("PBE"), order=0)

    def identity() -> str:
        if consumer == "tensor":
            return tensor_source_identity()
        return emit_cuda(program)[1]["identity"]

    original = identity()
    dependency = assets / "src/runtime/resource_usage.hpp"
    dependency.write_text(dependency.read_text() + "\n// Changed observation input.\n")
    assert identity() != original


def test_wheel_grid_compiler_links_without_checkout_or_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile and link the production JIT grid from the wheel payload only."""
    from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generativeqc_compiler.common.cuda_target import cuda_target_info
    from generativeqc_compiler.common.native_runtime import compile_runtime
    from generativeqc_compiler.common.provenance import find_nvcc
    from generativeqc_compiler.dft.ao_cuda import emit_grid_source

    compiler = find_nvcc()
    if compiler is None:
        pytest.skip("CUDA compiler required; no device is used")
    assets = _compiler_wheel_payload(tmp_path, monkeypatch)
    # Neither the compiler working directory nor ambient include flags may
    # supply a header omitted from the installed payload.
    monkeypatch.chdir(tmp_path)
    for name in (
        "CPATH",
        "CPLUS_INCLUDE_PATH",
        "C_INCLUDE_PATH",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    source, _, headers = emit_grid_source()
    assert all(header.is_relative_to(assets) for header in headers)
    path = tmp_path / "grid.cu"
    path.write_text(source, encoding="utf-8")
    artifact = compile_runtime(
        CudaCompilerAdapter(compiler, cuda_target_info("sm_120")),
        tmp_path / "compiled",
        path,
        headers=headers,
        libraries=("cublas",),
        options=(
            "-std=c++20",
            "--fmad=false",
            f"-I{assets / 'src/dft'}",
            f"-I{assets / 'src'}",
            f"-I{assets / 'include'}",
        ),
    )
    assert artifact.library.is_file() and artifact.library.stat().st_size > 0


def test_project_metadata_declares_cpu_and_cuda_wheel_variants() -> None:
    import os
    import tempfile

    import tomllib
    from scikit_build_core.build import prepare_metadata_for_build_wheel

    from tools.wheel_metadata import resolve_wheel_metadata

    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    assert set(project["project"]["dynamic"]) == {"version", "dependencies"}
    assert "cuda12" not in project["project"]["optional-dependencies"]

    cpu_meta = resolve_wheel_metadata(root, cuda=False)
    cuda_meta = resolve_wheel_metadata(root, cuda=True)
    assert "+" not in cpu_meta["version"]
    assert cuda_meta["version"] == f"{cpu_meta['version']}+cu129"
    assert not any(
        dep.lstrip().startswith("nvidia-") for dep in cpu_meta["dependencies"]
    )
    required = {
        "nvidia-cublas-cu12",
        "nvidia-cusolver-cu12",
        "nvidia-cusparse-cu12",
        "nvidia-cuda-runtime-cu12",
        "nvidia-nvjitlink-cu12",
    }
    assert required <= {
        dependency.split(">=", 1)[0] for dependency in cuda_meta["dependencies"]
    }

    previous_cuda = os.environ.get("GENERATIVEQC_ENABLE_CUDA")
    previous_local = os.environ.get("GENERATIVEQC_WHEEL_LOCAL_VERSION")
    previous_cwd = Path.cwd()
    try:
        os.chdir(root)
        os.environ.pop("GENERATIVEQC_WHEEL_LOCAL_VERSION", None)
        for cuda_flag, expected_version, expect_nvidia in (
            ("OFF", cpu_meta["version"], False),
            ("ON", cuda_meta["version"], True),
        ):
            os.environ["GENERATIVEQC_ENABLE_CUDA"] = cuda_flag
            with tempfile.TemporaryDirectory() as directory:
                dist_info = prepare_metadata_for_build_wheel(directory)
                metadata_text = (Path(directory) / dist_info / "METADATA").read_text()
            assert f"Version: {expected_version}\n" in metadata_text
            requires_dist = [
                line.removeprefix("Requires-Dist:").strip()
                for line in metadata_text.splitlines()
                if line.startswith("Requires-Dist:")
            ]
            base_requires = [
                req
                for req in requires_dist
                if "extra ==" not in req and "extra==" not in req
            ]
            cuda_extra_requires = [
                req
                for req in requires_dist
                if 'extra == "cuda"' in req or "extra == 'cuda'" in req
            ]
            has_base_nvidia = any(
                req.startswith("nvidia-cublas-cu12") for req in base_requires
            )
            assert has_base_nvidia is expect_nvidia
            assert any(
                req.startswith("nvidia-cublas-cu12") for req in cuda_extra_requires
            )
    finally:
        os.chdir(previous_cwd)
        if previous_cuda is None:
            os.environ.pop("GENERATIVEQC_ENABLE_CUDA", None)
        else:
            os.environ["GENERATIVEQC_ENABLE_CUDA"] = previous_cuda
        if previous_local is None:
            os.environ.pop("GENERATIVEQC_WHEEL_LOCAL_VERSION", None)
        else:
            os.environ["GENERATIVEQC_WHEEL_LOCAL_VERSION"] = previous_local


def test_cibuildwheel_uses_base_dependencies_for_provider_smoke() -> None:
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/wheels.yml").read_text()
    assert "CIBW_TEST_EXTRAS" not in workflow


def _write_synthetic_elf64(
    path: Path,
    *,
    cuda_fatbin: bool = True,
    needed: tuple[str, ...] = (),
    runpath: str | None = None,
) -> Path:
    """Write a minimal ELF64 file with section headers, SHT_DYNAMIC, and strtab."""
    import struct

    # Sections: 0=NULL, 1=.shstrtab, 2=.dynstr, 3=.dynamic, [4=.nv_fatbin]
    shstr_names = [b"", b".shstrtab", b".dynstr", b".dynamic"]
    if cuda_fatbin:
        shstr_names.append(b".nv_fatbin")
    shstrtab = bytearray()
    shstr_offsets = []
    for name in shstr_names:
        shstr_offsets.append(len(shstrtab))
        shstrtab.extend(name + b"\x00")

    dynstr = bytearray(b"\x00")
    dyn_entries: list[tuple[int, int]] = []
    for lib in needed:
        offset = len(dynstr)
        dynstr.extend(lib.encode("utf-8") + b"\x00")
        dyn_entries.append((1, offset))  # DT_NEEDED
    if runpath is not None:
        offset = len(dynstr)
        dynstr.extend(runpath.encode("utf-8") + b"\x00")
        dyn_entries.append((29, offset))  # DT_RUNPATH
    dyn_entries.append((0, 0))  # DT_NULL
    dynamic_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    ehdr_size = 64
    shstr_off = ehdr_size
    dynstr_off = shstr_off + len(shstrtab)
    dynamic_off = dynstr_off + len(dynstr)
    shoff = dynamic_off + len(dynamic_bytes)
    shnum = len(shstr_names)

    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHH", ehdr, 58, 64, shnum, 1)  # shentsize=64, shnum, shstrndx=1

    def _shdr(
        name_off: int,
        sh_type: int,
        sh_offset: int,
        sh_size: int,
        sh_link: int = 0,
    ) -> bytes:
        return struct.pack(
            "<IIQQQQIIQQ",
            name_off,
            sh_type,
            0,
            0,
            sh_offset,
            sh_size,
            sh_link,
            0,
            1,
            0,
        )

    sections = [
        _shdr(0, 0, 0, 0),
        _shdr(shstr_offsets[1], 3, shstr_off, len(shstrtab)),
        _shdr(shstr_offsets[2], 3, dynstr_off, len(dynstr)),
        _shdr(shstr_offsets[3], 6, dynamic_off, len(dynamic_bytes), sh_link=2),
    ]
    if cuda_fatbin:
        sections.append(_shdr(shstr_offsets[4], 1, 0, 0))

    path.write_bytes(
        bytes(ehdr)
        + bytes(shstrtab)
        + bytes(dynstr)
        + dynamic_bytes
        + b"".join(sections)
    )
    return path


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_load_library_raises_oserror_when_implib_cudart_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Missing libcudart.so.12 for an implib-gen CUDA library must raise OSError, not SIGSEGV."""
    from generativeqc import cuda_backend

    cuda_lib = _write_synthetic_elf64(
        tmp_path / "libgenerativeqc.so",
        cuda_fatbin=True,
        needed=("libstdc++.so.6", "libc.so.6"),
    )
    assert cuda_backend.elf_has_cuda_device_image(cuda_lib)
    needed, runpaths = cuda_backend.elf_dynamic_info(cuda_lib)
    assert needed == frozenset({"libstdc++.so.6", "libc.so.6"})
    assert runpaths == ()

    def fail_cdll(path: str, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        if path == "libcudart.so.12":
            raise OSError("libcudart.so.12: cannot open shared object file")
        raise AssertionError(
            f"ctypes.CDLL must not dlopen {path!r} before libcudart.so.12 is verified"
        )

    monkeypatch.setattr(_cuda_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_cuda_runtime, "_cuda_runtime_handles", {})
    monkeypatch.setattr(_cuda_runtime, "preload_cuda_runtime_libraries", lambda: ())
    monkeypatch.setattr(_cuda_runtime.ctypes, "CDLL", fail_cdll)
    monkeypatch.setattr(_native.ctypes, "CDLL", fail_cdll)
    monkeypatch.setenv("GENERATIVEQC_LIBRARY", str(cuda_lib))

    with pytest.raises(OSError, match=r"libcudart\.so\.12.*LD_LIBRARY_PATH"):
        _native.load_library(device=device)


def test_ensure_cuda_runtime_skips_direct_dt_needed_and_honors_runpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct DT_NEEDED CUDA binaries rely on dlopen/RUNPATH; implib binaries honor $ORIGIN RUNPATH."""
    from generativeqc import cuda_backend

    # Case 1: local CMake build with direct DT_NEEDED libcudart.so.12 + RUNPATH.
    direct_lib = _write_synthetic_elf64(
        tmp_path / "direct.so",
        cuda_fatbin=True,
        needed=("libcudart.so.12", "libc.so.6"),
        runpath="/opt/cuda-12.9/lib64",
    )
    needed, runpaths = cuda_backend.elf_dynamic_info(direct_lib)
    assert "libcudart.so.12" in needed
    assert runpaths == ("/opt/cuda-12.9/lib64",)

    def forbid_cdll(path: str, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        raise AssertionError(f"unexpected CDLL({path!r}) for DT_NEEDED binary")

    monkeypatch.setattr(_cuda_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_cuda_runtime, "_cuda_runtime_handles", {})
    monkeypatch.setattr(_cuda_runtime, "preload_cuda_runtime_libraries", lambda: ())
    monkeypatch.setattr(_cuda_runtime.ctypes, "CDLL", forbid_cdll)
    _cuda_runtime.ensure_cuda_runtime_for_library(direct_lib)

    # Case 2: implib-gen binary whose $ORIGIN/cuda_libs runpath provides libcudart.so.12.
    cudart_dir = tmp_path / "cuda_libs"
    cudart_dir.mkdir()
    cudart_file = cudart_dir / "libcudart.so.12"
    cudart_file.touch()
    implib_lib = _write_synthetic_elf64(
        tmp_path / "implib.so",
        cuda_fatbin=True,
        needed=("libc.so.6",),
        runpath="$ORIGIN/cuda_libs",
    )
    probed: list[str] = []

    def fake_cdll(path: str, *args: typing.Any, **kwargs: typing.Any) -> object:
        probed.append(path)
        return object()

    monkeypatch.setattr(_cuda_runtime, "_cuda_runtime_handles", {})
    monkeypatch.setattr(_cuda_runtime.ctypes, "CDLL", fake_cdll)
    _cuda_runtime.ensure_cuda_runtime_for_library(implib_lib)
    assert probed == [str(cudart_file)]
    assert "libcudart.so.12" in _cuda_runtime._cuda_runtime_handles
