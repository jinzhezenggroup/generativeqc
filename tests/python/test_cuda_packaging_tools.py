"""Unit tests for single-arch CUDA backend packaging, PEP 503 index, and cold-fatbin CMake."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import pytest
from generativeqc import cuda_backend

from tools.generate_pep503_index import generate_pep503_index, normalize_project_name
from tools.package_cuda_backend import build_backend_manifest, package_cuda_backend

ROOT = Path(__file__).resolve().parents[2]


def _write_minimal_cuda_elf(path: Path) -> Path:
    shstrtab = b"\x00.shstrtab\x00.nv_fatbin\x00"
    shoff = 64 + len(shstrtab)
    pad = (8 - (shoff % 8)) % 8
    shoff += pad
    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = 2
    e_ident[5] = 1
    e_ident[6] = 1
    ehdr = bytes(e_ident) + struct.pack(
        "<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 2, 1
    )
    shdr_null = b"\x00" * 64
    shdr_str = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, 64, len(shstrtab), 0, 0, 1, 0)
    path.write_bytes(ehdr + shstrtab + (b"\x00" * pad) + shdr_null + shdr_str)
    return path


def test_package_cuda_backend_and_roundtrip_install(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    _write_minimal_cuda_elf(build_dir / "libgenerativeqc.so")
    force_path = _write_minimal_cuda_elf(
        build_dir / "libgenerativeqc_stationary_force.so"
    )
    (build_dir / "generativeqc_stationary_pbe_rks.json").write_text(
        json.dumps(
            {
                "symbol_prefix": "generativeqc_aot_pbe_rks_",
                "binary_sha256": "0" * 64,
                "binary_bytes": 1,
                "manifest_integrity_sha256": "f" * 64,
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "dist"
    archive_path, entry = package_cuda_backend(
        build_dir=build_dir,
        arch="sm_120",
        output_dir=out_dir,
        version="0.1.0",
        strip_binaries=False,
        require_provider_free=False,
        check_elf=False,
        probe_abi=False,
        abi_version_override=0,
        source_identity_override="abc123",
    )
    assert archive_path.is_file()
    assert (out_dir / f"{archive_path.name}.sha256").is_file()
    assert entry["arch"] == "sm_120"

    manifest_path = out_dir / "cuda-backends-manifest.json"
    manifest = build_backend_manifest(
        meta_files=list(out_dir.glob("*.meta.json")),
        output_path=manifest_path,
        base_urls=["https://example.invalid/v0.1.0"],
    )
    assert len(manifest["artifacts"]) == 1
    assert manifest["artifacts"][0]["urls"] == [
        f"https://example.invalid/v0.1.0/{archive_path.name}"
    ]

    installed = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version="0.1.0",
        manifest=manifest_path,
        cache_root=tmp_path / "cache",
    )
    assert installed.arch == "sm_120"
    assert installed.source_identity == "abc123"
    assert (installed.root / "libgenerativeqc_stationary_force.so").is_file()
    staged_manifest = json.loads(
        (installed.root / "generativeqc_stationary_pbe_rks.json").read_text(
            encoding="utf-8"
        )
    )
    expected_force_sha = hashlib.sha256(force_path.read_bytes()).hexdigest()
    assert staged_manifest["binary_sha256"] == expected_force_sha
    assert staged_manifest["binary_bytes"] == force_path.stat().st_size
    from generativeqc_compiler.method.stationary_cuda import (
        stationary_aot_manifest_integrity,
    )

    assert staged_manifest["manifest_integrity_sha256"] == (
        stationary_aot_manifest_integrity(staged_manifest)
    )


def test_generate_pep503_index(tmp_path: Path) -> None:
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    wheel_name = "generativeqc-0.1.0+cu129-py3-none-manylinux_2_28_x86_64.whl"
    wheel_path = wheel_dir / wheel_name
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(
            "generativeqc-0.1.0+cu129.dist-info/METADATA",
            "Metadata-Version: 2.4\nName: GenerativeQC\nVersion: 0.1.0+cu129\nRequires-Python: >=3.10\n",
        )
    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()

    index_dir = tmp_path / "simple"
    written = generate_pep503_index(
        wheel_paths=[wheel_path],
        output_dir=index_dir,
        base_url="https://github.com/jinzhezenggroup/generativeqc/releases/download/v0.1.0",
    )
    assert len(written) == 2
    assert normalize_project_name("Generative_QC") == "generative-qc"

    root_html = (index_dir / "index.html").read_text(encoding="utf-8")
    assert 'href="generativeqc/"' in root_html

    pkg_html = (index_dir / "generativeqc" / "index.html").read_text(encoding="utf-8")
    assert f"#sha256={digest}" in pkg_html
    assert 'data-requires-python="&gt;=3.10"' in pkg_html
    assert "generativeqc-0.1.0%2Bcu129-py3-none-manylinux_2_28_x86_64.whl" in pkg_html


def test_cmake_cold_cuda_compression_flag_resolution(tmp_path: Path) -> None:
    cmake_exe = shutil.which("cmake")
    if cmake_exe is None:
        pytest.skip("cmake not installed")

    script = tmp_path / "check_compression.cmake"
    script.write_text(
        f"""
include("{ROOT / "cmake" / "GenerativeQCCudaCompression.cmake"}")
set(CMAKE_CUDA_COMPILER_VERSION "12.9.1")
set(GENERATIVEQC_CUDA_FATBIN_COMPRESS_MODE "size")
generativeqc_resolve_cuda_compression_flag(FLAG_SIZE)
if(NOT FLAG_SIZE STREQUAL "-Xfatbin=--compress-mode=size")
  message(FATAL_ERROR "Unexpected size flag: ${{FLAG_SIZE}}")
endif()
set(GENERATIVEQC_CUDA_FATBIN_COMPRESS_MODE "legacy")
generativeqc_resolve_cuda_compression_flag(FLAG_LEGACY)
if(NOT FLAG_LEGACY STREQUAL "-Xfatbin=-compress-all")
  message(FATAL_ERROR "Unexpected legacy flag: ${{FLAG_LEGACY}}")
endif()
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [cmake_exe, "-P", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_package_cuda_backend_hessian_slim_and_combined_manifest(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    _write_minimal_cuda_elf(build_dir / "libgenerativeqc.so")

    out_dir = tmp_path / "dist"
    std_archive, std_entry = package_cuda_backend(
        build_dir=build_dir,
        arch="sm_120",
        output_dir=out_dir,
        version="0.1.0",
        variant="standard",
        strip_binaries=False,
        require_provider_free=False,
        check_elf=False,
        probe_abi=False,
        abi_version_override=0,
        hessian_aot_version_override=0,
    )
    assert std_entry["variant"] == "standard"
    assert std_entry["hessian_aot_version"] == 0
    assert "hessian-slim" not in std_archive.name

    # Packaging hessian-slim without linked CUDA Hessian AOT v2 fails closed.
    with pytest.raises(ValueError, match="does not expose linked CUDA Hessian AOT v2"):
        package_cuda_backend(
            build_dir=build_dir,
            arch="sm_120",
            output_dir=out_dir,
            version="0.1.0",
            variant="hessian-slim",
            strip_binaries=False,
            require_provider_free=False,
            check_elf=False,
            probe_abi=False,
            abi_version_override=0,
            hessian_aot_version_override=0,
        )

    slim_archive, slim_entry = package_cuda_backend(
        build_dir=build_dir,
        arch="sm_120",
        output_dir=out_dir,
        version="0.1.0",
        variant="hessian-slim",
        strip_binaries=False,
        require_provider_free=False,
        check_elf=False,
        probe_abi=False,
        abi_version_override=0,
        hessian_aot_version_override=2,
    )
    assert slim_entry["variant"] == "hessian-slim"
    assert slim_entry["hessian_aot_version"] == 2
    assert slim_entry["hessian_aot_profile"] == "slim"
    assert slim_archive.name.startswith(
        "generativeqc-cuda-hessian-slim-0.1.0-cu129-sm_120-"
    )

    manifest_path = out_dir / "cuda-backends-manifest.json"
    manifest = build_backend_manifest(
        meta_files=list(out_dir.glob("*.meta.json")),
        output_path=manifest_path,
        base_urls=["https://example.invalid/v0.1.0"],
    )
    assert len(manifest["artifacts"]) == 2
    by_variant = {item["variant"]: item for item in manifest["artifacts"]}
    assert set(by_variant) == {"standard", "hessian-slim"}
    assert by_variant["hessian-slim"]["hessian_aot_version"] == 2

    installed = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version="0.1.0",
        variant="hessian-slim",
        manifest=manifest_path,
        cache_root=tmp_path / "cache",
    )
    assert installed.variant == "hessian-slim"
    assert installed.has_hessian_aot is True
    assert installed.hessian_aot_profile == "slim"


def test_cmake_hessian_aot_profile_resolution(tmp_path: Path) -> None:
    import sys

    cmake_exe = shutil.which("cmake")
    if cmake_exe is None:
        pytest.skip("cmake not installed")

    slim_dir = tmp_path / "slim"
    slim_dir.mkdir()
    slim_script = slim_dir / "check_slim.cmake"
    slim_script.write_text(
        f"""
set(PROJECT_SOURCE_DIR "{ROOT}")
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT}")
set(CMAKE_CURRENT_BINARY_DIR "{slim_dir}")
set(Python3_EXECUTABLE "{sys.executable}")
function(set_property)
endfunction()
include("{ROOT / "cmake" / "GenerativeQCHessianAot.cmake"}")
set(GENERATIVEQC_HESSIAN_AOT_PROFILE "slim")
generativeqc_resolve_hessian_aot_inventory(SLIM_INV "")
file(WRITE "{slim_dir / "resolved.txt"}" "${{SLIM_INV}}")
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [cmake_exe, "-P", str(slim_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (
        "Hessian AOT (slim): slim factorized orbital-d/auxiliary-f closure"
        in res.stdout
    )
    inv_path = Path((slim_dir / "resolved.txt").read_text(encoding="utf-8").strip())
    data = json.loads(inv_path.read_text(encoding="utf-8"))
    assert data["integral_schedule"] == "factorized"
    for item in data["integrals"]:
        ang = item["angular"]
        if item["family"] == "coulomb_metric":
            assert max(ang) <= 3
        elif item["family"] == "three_center_eri":
            assert max(ang[:2]) <= 2 and ang[2] <= 3
        else:
            assert max(ang) <= 2

    bad_script = tmp_path / "check_bad.cmake"
    bad_script.write_text(
        f"""
set(PROJECT_SOURCE_DIR "{ROOT}")
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT}")
set(CMAKE_CURRENT_BINARY_DIR "{tmp_path / "bad"}")
set(Python3_EXECUTABLE "{sys.executable}")
include("{ROOT / "cmake" / "GenerativeQCHessianAot.cmake"}")
set(GENERATIVEQC_HESSIAN_AOT_PROFILE "unknown-profile")
generativeqc_resolve_hessian_aot_inventory(BAD_INV "")
""",
        encoding="utf-8",
    )
    bad = subprocess.run(
        [cmake_exe, "-P", str(bad_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "Invalid GENERATIVEQC_HESSIAN_AOT_PROFILE" in bad.stderr
