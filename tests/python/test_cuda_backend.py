"""Unit tests for PyPI CUDA backend detection, verification, caching, and CLI."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import tarfile
from pathlib import Path
from typing import Any

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from generativeqc import cuda_backend, cuda_cli

ROOT = Path(__file__).resolve().parents[2]


def _make_minimal_elf64(path: Path, *, sections: tuple[bytes, ...]) -> Path:
    """Create a valid minimal ELF64 binary with the requested section names."""
    # Section 0 is SHT_NULL, section 1 is .shstrtab containing all names.
    shstrtab = bytearray(b"\x00.shstrtab\x00")
    for name in sections:
        shstrtab.extend(name + b"\x00")

    ehdr_size = 64
    shstr_offset = ehdr_size
    shoff = shstr_offset + len(shstrtab)
    # Pad shoff to 8-byte alignment
    pad = (8 - (shoff % 8)) % 8
    shoff += pad

    # Build ELF64 header
    e_ident = bytearray(16)
    e_ident[0:4] = b"\x7fELF"
    e_ident[4] = 2  # ELFCLASS64
    e_ident[5] = 1  # ELFDATA2LSB
    e_ident[6] = 1  # EV_CURRENT
    ehdr = bytes(e_ident) + struct.pack(
        "<HHIQQQIHHHHHH",
        3,  # ET_DYN
        62,  # EM_X86_64
        1,  # EV_CURRENT
        0,  # e_entry
        0,  # e_phoff
        shoff,  # e_shoff
        0,  # e_flags
        ehdr_size,  # e_ehsize
        0,  # e_phentsize
        0,  # e_phnum
        64,  # e_shentsize
        2,  # e_shnum (NULL + .shstrtab)
        1,  # e_shstrndx
    )
    shdr_null = b"\x00" * 64
    shdr_shstr = struct.pack(
        "<IIQQQQIIQQ",
        1,  # sh_name -> ".shstrtab"
        3,  # SHT_STRTAB
        0,  # sh_flags
        0,  # sh_addr
        shstr_offset,  # sh_offset
        len(shstrtab),  # sh_size
        0,  # sh_link
        0,  # sh_info
        1,  # sh_addralign
        0,  # sh_entsize
    )
    path.write_bytes(ehdr + bytes(shstrtab) + (b"\x00" * pad) + shdr_null + shdr_shstr)
    return path


def _make_backend_archive(
    dest_dir: Path,
    *,
    arch: str = "sm_120",
    version: str = "0.1.0",
    abi_version: int = 0,
    variant: str = cuda_backend.DEFAULT_BACKEND_VARIANT,
    hessian_aot_version: int = 0,
    hessian_aot_profile: str = "",
    extra_members: list[tuple[tarfile.TarInfo, bytes | None]] | None = None,
) -> tuple[Path, Path, str]:
    """Create a verifiable synthetic CUDA backend archive and local manifest."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    lib_path = _make_minimal_elf64(
        dest_dir / "_tmp_libgenerativeqc.so", sections=(b".text", b".nv_fatbin")
    )
    lib_bytes = lib_path.read_bytes()
    lib_path.unlink()
    lib_sha = hashlib.sha256(lib_bytes).hexdigest()

    backend_meta = {
        "schema_version": 1,
        "version": version,
        "cuda_local_version": "cu129",
        "arch": arch,
        "variant": variant,
        "hessian_aot_version": hessian_aot_version,
        "hessian_aot_profile": hessian_aot_profile,
        "platform": cuda_backend.current_platform_tag(),
        "abi_version": abi_version,
        "source_identity": "test-source-identity",
        "stripped": True,
        "files": {"libgenerativeqc.so": lib_sha},
    }
    meta_bytes = json.dumps(backend_meta, indent=2, sort_keys=True).encode("utf-8")

    variant_prefix = (
        "" if variant == cuda_backend.DEFAULT_BACKEND_VARIANT else f"{variant}-"
    )
    archive_name = (
        f"generativeqc-cuda-{variant_prefix}{version}-cu129-{arch}-"
        f"{cuda_backend.current_platform_tag()}.tar.gz"
    )
    archive_path = dest_dir / archive_name
    with tarfile.open(archive_path, mode="w:gz") as tar:
        lib_info = tarfile.TarInfo("libgenerativeqc.so")
        lib_info.size = len(lib_bytes)
        lib_info.mode = 0o755
        tar.addfile(lib_info, io.BytesIO(lib_bytes))

        meta_info = tarfile.TarInfo("backend.json")
        meta_info.size = len(meta_bytes)
        meta_info.mode = 0o644
        tar.addfile(meta_info, io.BytesIO(meta_bytes))

        if extra_members:
            for info, data in extra_members:
                if data is None:
                    tar.addfile(info)
                else:
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))

    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "version": version,
        "cuda_local_version": "cu129",
        "abi_version": abi_version,
        "artifacts": [
            {
                "arch": arch,
                "variant": variant,
                "hessian_aot_version": hessian_aot_version,
                "hessian_aot_profile": hessian_aot_profile,
                "filename": archive_name,
                "sha256": archive_sha,
                "size_bytes": archive_path.stat().st_size,
                "cuda_local_version": "cu129",
                "abi_version": abi_version,
                "platform": cuda_backend.current_platform_tag(),
                "source_identity": "test-source-identity",
                "urls": [],
            }
        ],
    }
    manifest_path = dest_dir / "cuda-backends-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return archive_path, manifest_path, archive_sha


def test_select_backend_arch_matrix() -> None:
    rtx5090 = cuda_backend.CudaDeviceInfo(0, "NVIDIA GeForce RTX 5090", 12, 0)
    h100 = cuda_backend.CudaDeviceInfo(0, "NVIDIA H100", 9, 0)
    a100 = cuda_backend.CudaDeviceInfo(0, "NVIDIA A100", 8, 0)
    rtx4090 = cuda_backend.CudaDeviceInfo(0, "NVIDIA GeForce RTX 4090", 8, 9)
    rtx3090 = cuda_backend.CudaDeviceInfo(0, "NVIDIA GeForce RTX 3090", 8, 6)
    v100 = cuda_backend.CudaDeviceInfo(0, "NVIDIA V100", 7, 0)
    future = cuda_backend.CudaDeviceInfo(0, "NVIDIA Future", 12, 1)

    assert cuda_backend.select_backend_arch([rtx5090]) == "sm_120"
    assert cuda_backend.select_backend_arch([h100]) == "sm_90"
    assert cuda_backend.select_backend_arch([a100]) == "sm_80"
    assert cuda_backend.select_backend_arch([rtx4090]) == "sm_80"
    assert cuda_backend.select_backend_arch([rtx3090]) == "sm_80"
    assert cuda_backend.select_backend_arch([v100]) is None
    assert cuda_backend.select_backend_arch([]) is None
    assert cuda_backend.select_backend_arch([future]) == "sm_120"
    assert (
        cuda_backend.select_backend_arch([rtx5090], available_arches=("sm_80",))
        == "sm_80"
    )

    multi = [
        cuda_backend.CudaDeviceInfo(0, "NVIDIA A100", 8, 0),
        cuda_backend.CudaDeviceInfo(1, "NVIDIA GeForce RTX 5090", 12, 0),
    ]
    assert cuda_backend.select_backend_arch(multi, device_id=0) == "sm_80"
    assert cuda_backend.select_backend_arch(multi, device_id=1) == "sm_120"


def test_elf_has_cuda_device_image_detection(tmp_path: Path) -> None:
    cpu_so = _make_minimal_elf64(
        tmp_path / "libcpu.so", sections=(b".text", b".rodata")
    )
    cuda_so = _make_minimal_elf64(
        tmp_path / "libcuda.so", sections=(b".text", b".nv_fatbin")
    )
    plain_file = tmp_path / "not_elf.bin"
    plain_file.write_bytes(b"hello world")

    assert cuda_backend.elf_has_cuda_device_image(cpu_so) is False
    assert cuda_backend.elf_has_cuda_device_image(cuda_so) is True
    assert cuda_backend.elf_has_cuda_device_image(plain_file) is False
    assert cuda_backend.elf_has_cuda_device_image(tmp_path / "missing.so") is False


def test_install_validate_and_tamper_rejection(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    cache_dir = tmp_path / "cache"
    archive_path, manifest_path, _ = _make_backend_archive(dist_dir, arch="sm_120")

    installed = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version="0.1.0",
        manifest=manifest_path,
        cache_root=cache_dir,
    )
    assert installed.arch == "sm_120"
    assert installed.library_path.is_file()
    assert installed.origin == "cache"

    # Second call hits validated cache without needing archive re-extraction.
    cached = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version="0.1.0",
        manifest=manifest_path,
        cache_root=cache_dir,
    )
    assert cached.library_path == installed.library_path

    # Tampering with installed library fails SHA-256 verification.
    installed.library_path.write_bytes(installed.library_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 integrity mismatch"):
        cuda_backend.validate_backend_directory(
            installed.root, expected_version="0.1.0", expected_abi=0
        )

    # Tampering with archive fails before publishing into cache.
    archive_path.write_bytes(archive_path.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        cuda_backend.install_cuda_backend(
            arch="sm_120",
            version="0.1.0",
            manifest=manifest_path,
            cache_root=tmp_path / "cache2",
        )


def test_install_rejects_path_traversal_and_symlinks(tmp_path: Path) -> None:
    traversal_info = tarfile.TarInfo("../escape.so")
    traversal_dir = tmp_path / "traversal"
    _, manifest_trav, _ = _make_backend_archive(
        traversal_dir,
        arch="sm_120",
        extra_members=[(traversal_info, b"evil")],
    )
    with pytest.raises(ValueError, match="escapes staging root"):
        cuda_backend.install_cuda_backend(
            arch="sm_120",
            version="0.1.0",
            manifest=manifest_trav,
            cache_root=tmp_path / "cache_trav",
        )

    sym_info = tarfile.TarInfo("link.so")
    sym_info.type = tarfile.SYMTYPE
    sym_info.linkname = "/etc/passwd"
    symlink_dir = tmp_path / "symlink"
    _, manifest_sym, _ = _make_backend_archive(
        symlink_dir,
        arch="sm_120",
        extra_members=[(sym_info, None)],
    )
    with pytest.raises(ValueError, match="forbidden link"):
        cuda_backend.install_cuda_backend(
            arch="sm_120",
            version="0.1.0",
            manifest=manifest_sym,
            cache_root=tmp_path / "cache_sym",
        )


def test_resolve_cuda_library_path_tiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "cpu").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cuda").mkdir(parents=True, exist_ok=True)
    cpu_so = _make_minimal_elf64(
        tmp_path / "cpu" / "libgenerativeqc.so", sections=(b".text",)
    )
    cuda_so = _make_minimal_elf64(
        tmp_path / "cuda" / "libgenerativeqc.so", sections=(b".text", b".nv_fatbin")
    )

    monkeypatch.delenv("GENERATIVEQC_CUDA_BACKEND_DIR", raising=False)
    monkeypatch.setenv("GENERATIVEQC_CUDA_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("GENERATIVEQC_CUDA_AUTO_FETCH", "0")
    monkeypatch.setattr(cuda_backend, "base_package_version", lambda: "0.1.0")
    monkeypatch.setattr(
        cuda_backend,
        "detect_host_cuda_devices",
        lambda: (cuda_backend.CudaDeviceInfo(0, "NVIDIA GeForce RTX 5090", 12, 0),),
    )

    # Tier 2: bundled CUDA library returns None (zero overhead).
    assert cuda_backend.resolve_cuda_library_path(cuda_so) is None

    # Tier 3a: explicit GENERATIVEQC_CUDA_BACKEND_DIR wins over cache.
    monkeypatch.setenv("GENERATIVEQC_CUDA_BACKEND_DIR", str(cuda_so.parent))
    assert cuda_backend.resolve_cuda_library_path(cpu_so) == cuda_so.resolve()
    monkeypatch.delenv("GENERATIVEQC_CUDA_BACKEND_DIR")

    # Tier 4: verified cache resolution.
    _, manifest_path, _ = _make_backend_archive(tmp_path / "dist", arch="sm_120")
    cache_root = tmp_path / "verified_cache"
    installed = cuda_backend.install_cuda_backend(
        arch="sm_120", version="0.1.0", manifest=manifest_path, cache_root=cache_root
    )
    monkeypatch.setenv("GENERATIVEQC_CUDA_CACHE_DIR", str(cache_root))
    assert cuda_backend.resolve_cuda_library_path(cpu_so) == installed.library_path

    # Tier 5 disabled: auto-fetch=0 fails closed with actionable guidance.
    monkeypatch.setenv("GENERATIVEQC_CUDA_CACHE_DIR", str(tmp_path / "no_cache"))
    with pytest.raises(RuntimeError, match="GENERATIVEQC_CUDA_AUTO_FETCH=0"):
        cuda_backend.resolve_cuda_library_path(cpu_so)


def test_pyproject_cuda_extra_synced_with_packaging_dependencies() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        data: dict[str, Any] = tomllib.load(handle)
    packaging_cuda = data["tool"]["generativeqc"]["packaging"]["cuda-dependencies"]
    optional_cuda = data["project"]["optional-dependencies"]["cuda"]
    assert optional_cuda == packaging_cuda
    assert (
        data["project"]["scripts"]["generativeqc-cuda"] == "generativeqc.cuda_cli:main"
    )


def test_cuda_cli_install_status_and_clear_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, manifest_path, _ = _make_backend_archive(tmp_path / "dist", arch="sm_120")
    cache_root = tmp_path / "cli_cache"
    monkeypatch.setenv("GENERATIVEQC_CUDA_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(cuda_backend, "base_package_version", lambda: "0.1.0")
    monkeypatch.setattr(
        cuda_backend,
        "detect_host_cuda_devices",
        lambda: (cuda_backend.CudaDeviceInfo(0, "NVIDIA GeForce RTX 5090", 12, 0),),
    )

    rc = cuda_cli.main(
        [
            "install",
            "--arch",
            "auto",
            "--version",
            "0.1.0",
            "--manifest",
            str(manifest_path),
            "--dir",
            str(cache_root),
            "--json",
        ]
    )
    assert rc == 0
    install_payload = json.loads(capsys.readouterr().out)
    assert install_payload["arch"] == "sm_120"

    rc = cuda_cli.main(["status", "--json"])
    assert rc == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["recommended_arch"] == "sm_120"

    rc = cuda_cli.main(["clear-cache", "--dir", str(cache_root), "--json"])
    assert rc == 0
    clear_payload = json.loads(capsys.readouterr().out)
    assert len(clear_payload["removed"]) == 1


def test_default_mirrors_target_github_releases_and_race_fastest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mirrors = cuda_backend.configured_mirrors("0.1.0")
    names = [name for name, _ in mirrors]
    assert names == ["github", "ghfast", "gh-proxy"]
    for _, url in mirrors:
        assert "github.com/jinzhezenggroup/generativeqc/releases/download/v0.1.0" in url
        assert "huggingface.co" not in url
        assert "modelscope.cn" not in url

    latencies = {
        "https://slow.invalid/a": 0.80,
        "https://fast.invalid/a": 0.05,
        "https://mid.invalid/a": 0.25,
    }

    def _fake_probe(url: str, *, timeout: float = 5.0) -> float:
        _ = timeout
        if url not in latencies:
            msg = "unreachable"
            raise OSError(msg)
        return latencies[url]

    monkeypatch.setattr(cuda_backend, "_probe_url_latency", _fake_probe)
    ordered = cuda_backend.select_fastest_mirror(
        [
            "https://slow.invalid/a",
            "https://dead.invalid/a",
            "https://fast.invalid/a",
            "https://mid.invalid/a",
        ]
    )
    assert ordered == [
        "https://fast.invalid/a",
        "https://mid.invalid/a",
        "https://slow.invalid/a",
        "https://dead.invalid/a",
    ]


def test_hessian_slim_variant_install_preference_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dist_dir = tmp_path / "dist"
    cache_dir = tmp_path / "cache"
    std_archive, std_manifest_path, _ = _make_backend_archive(
        dist_dir,
        arch="sm_120",
        version="0.1.0",
        variant="standard",
        hessian_aot_version=0,
    )
    std_manifest = json.loads(std_manifest_path.read_text(encoding="utf-8"))
    _, slim_manifest_path, _ = _make_backend_archive(
        dist_dir,
        arch="sm_120",
        version="0.1.0",
        variant="hessian-slim",
        hessian_aot_version=2,
        hessian_aot_profile="slim",
    )
    slim_manifest = json.loads(slim_manifest_path.read_text(encoding="utf-8"))
    combined = {
        **std_manifest,
        "artifacts": [*std_manifest["artifacts"], *slim_manifest["artifacts"]],
    }
    combined_manifest_path = dist_dir / "cuda-backends-manifest.json"
    combined_manifest_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    # Standard and hessian-slim live in sibling cache slots without colliding.
    std_installed = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version="0.1.0",
        variant="standard",
        manifest=combined_manifest_path,
        cache_root=cache_dir,
    )
    slim_installed = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version="0.1.0",
        variant="hessian-slim",
        manifest=combined_manifest_path,
        cache_root=cache_dir,
    )
    assert std_installed.root.name == "cu129-sm_120"
    assert slim_installed.root.name == "cu129-sm_120-hessian-slim"
    assert std_installed.has_hessian_aot is False
    assert slim_installed.has_hessian_aot is True
    assert slim_installed.hessian_aot_version == 2
    assert slim_installed.hessian_aot_profile == "slim"

    # Installing a non-Hessian archive into --variant hessian-slim fails closed.
    with pytest.raises(ValueError, match="CUDA Hessian AOT v2"):
        cuda_backend.install_cuda_backend(
            arch="sm_120",
            version="0.1.0",
            variant="hessian-slim",
            url=str(std_archive),
            cache_root=tmp_path / "bad_cache",
        )

    (tmp_path / "cpu").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cuda").mkdir(parents=True, exist_ok=True)
    cpu_so = _make_minimal_elf64(
        tmp_path / "cpu" / "libgenerativeqc.so", sections=(b".text",)
    )
    cuda_so = _make_minimal_elf64(
        tmp_path / "cuda" / "libgenerativeqc.so", sections=(b".text", b".nv_fatbin")
    )
    monkeypatch.delenv("GENERATIVEQC_CUDA_BACKEND_DIR", raising=False)
    monkeypatch.delenv("GENERATIVEQC_CUDA_BACKEND_VARIANT", raising=False)
    monkeypatch.setenv("GENERATIVEQC_CUDA_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GENERATIVEQC_CUDA_AUTO_FETCH", "0")
    monkeypatch.setattr(cuda_backend, "base_package_version", lambda: "0.1.0")
    monkeypatch.setattr(
        cuda_backend,
        "detect_host_cuda_devices",
        lambda: (cuda_backend.CudaDeviceInfo(0, "NVIDIA GeForce RTX 5090", 12, 0),),
    )

    # Automatic preference picks an already-installed hessian-slim backend.
    assert cuda_backend.resolve_cuda_library_path(cpu_so) == slim_installed.library_path

    # Explicit GENERATIVEQC_CUDA_BACKEND_VARIANT=standard selects standard.
    monkeypatch.setenv("GENERATIVEQC_CUDA_BACKEND_VARIANT", "standard")
    assert cuda_backend.resolve_cuda_library_path(cpu_so) == std_installed.library_path

    # Explicit GENERATIVEQC_CUDA_BACKEND_VARIANT=hessian-slim overrides a bundled
    # CUDA wheel that lacks linked Hessian AOT, but keeps a bundled Hessian build.
    monkeypatch.setenv("GENERATIVEQC_CUDA_BACKEND_VARIANT", "hessian-slim")
    monkeypatch.setattr(cuda_backend, "probe_library_hessian_aot_version", lambda _p: 0)
    assert (
        cuda_backend.resolve_cuda_library_path(cuda_so) == slim_installed.library_path
    )
    monkeypatch.setattr(cuda_backend, "probe_library_hessian_aot_version", lambda _p: 2)
    assert cuda_backend.resolve_cuda_library_path(cuda_so) is None

    # Invalid variant environment variable fails closed.
    monkeypatch.setenv("GENERATIVEQC_CUDA_BACKEND_VARIANT", "invalid-flavor")
    with pytest.raises(ValueError, match="Unsupported CUDA backend variant"):
        cuda_backend.resolve_cuda_library_path(cpu_so)
    monkeypatch.delenv("GENERATIVEQC_CUDA_BACKEND_VARIANT", raising=False)

    # CLI --hessian shorthand, conflict check, and status reporting.
    rc = cuda_cli.main(
        [
            "install",
            "--arch",
            "sm_120",
            "--hessian",
            "--version",
            "0.1.0",
            "--manifest",
            str(combined_manifest_path),
            "--dir",
            str(cache_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["variant"] == "hessian-slim"
    assert payload["has_hessian_aot"] is True
    assert payload["hessian_aot_version"] == 2

    rc_conflict = cuda_cli.main(["install", "--hessian", "--variant", "standard"])
    assert rc_conflict == 1
    assert "--hessian cannot be combined" in capsys.readouterr().err

    monkeypatch.setattr(
        "generativeqc._native._candidate_paths",
        lambda: (cpu_so,),
    )
    rc_status = cuda_cli.main(["status"])
    assert rc_status == 0
    status_text = capsys.readouterr().out
    assert "variant=hessian-slim" in status_text
    assert "hessian_aot=v2/slim" in status_text

    rc_status_json = cuda_cli.main(["status", "--json"])
    assert rc_status_json == 0
    status_json = json.loads(capsys.readouterr().out)
    assert status_json["active_has_hessian_aot"] is True
    assert status_json["active_backend"]["variant"] == "hessian-slim"


def test_native_hessian_bridge_error_mentions_hessian_slim_install() -> None:
    from types import SimpleNamespace

    from generativeqc import _native_hessian

    missing_lib = SimpleNamespace()
    with pytest.raises(
        NotImplementedError,
        match=r"no Python/JIT fallback.*generativeqc-cuda install --variant hessian-slim",
    ):
        _native_hessian.cuda_hessian_bridge(missing_lib)

    class _ZeroVersion:
        def __init__(self) -> None:
            self.argtypes: list[object] = []
            self.restype: object = None

        def __call__(self) -> int:
            return 0

    no_aot_lib = SimpleNamespace(
        generativeqc_ks_hessian_cuda_version_v2=_ZeroVersion(),
        generativeqc_ks_hessian_cuda_v2=object(),
    )
    with pytest.raises(
        NotImplementedError,
        match=r"no Python/JIT fallback.*generativeqc-cuda install --variant hessian-slim",
    ):
        _native_hessian.cuda_hessian_bridge(no_aot_lib)


def test_cached_and_entry_point_discovery_rejects_higher_sm_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lower-SM GPUs must never load higher-SM backends, and symlinks must be rejected pre-resolve."""
    from generativeqc import _native

    # 1. Pre-resolve symlink rejection inside root directory.
    root = tmp_path / "backend_root"
    root.mkdir()
    real_so = root / "libgenerativeqc.so"
    real_so.write_bytes(b"\x7fELF" + b"\x00" * 64)
    link_so = root / "link.so"
    link_so.symlink_to(real_so)
    with pytest.raises(ValueError, match="Symlink entries are forbidden"):
        cuda_backend._safe_relative_path(root, "link.so")

    # 2. Cached backend discovery: sm_120 must NOT be returned for sm_80 or sm_90,
    #    while sm_80 IS compatible with sm_90 and sm_120.
    cache_root = tmp_path / "cache"
    _sm120_archive, sm120_manifest, _sha = _make_backend_archive(
        tmp_path / "manifest", arch="sm_120", version="0.1.0"
    )
    # Installing with version=None against an explicit manifest whose version differs
    # from base_package_version() must validate against the manifest's version.
    monkeypatch.setattr(cuda_backend, "base_package_version", lambda: "9.9.9")
    installed_120 = cuda_backend.install_cuda_backend(
        arch="sm_120",
        version=None,
        manifest=str(sm120_manifest),
        cache_root=cache_root,
    )
    assert installed_120.arch == "sm_120"
    assert installed_120.version == "0.1.0"

    assert (
        cuda_backend._discover_cached_backend(
            expected_version="0.1.0",
            expected_abi=_native.ABI_VERSION,
            preferred_arch="sm_80",
            cache_root=cache_root,
        )
        is None
    )
    assert (
        cuda_backend._discover_cached_backend(
            expected_version="0.1.0",
            expected_abi=_native.ABI_VERSION,
            preferred_arch="sm_90",
            cache_root=cache_root,
        )
        is None
    )
    found_120 = cuda_backend._discover_cached_backend(
        expected_version="0.1.0",
        expected_abi=_native.ABI_VERSION,
        preferred_arch="sm_120",
        cache_root=cache_root,
    )
    assert found_120 is not None and found_120.arch == "sm_120"

    # Entry-point discovery must likewise reject sm_120 on sm_80.
    class _FakeEp:
        def load(self) -> object:
            return lambda: installed_120.library_path.parent

    monkeypatch.setattr(
        cuda_backend.importlib.metadata,
        "entry_points",
        lambda group: [_FakeEp()] if group == cuda_backend.ENTRY_POINT_GROUP else [],
    )
    assert (
        cuda_backend._discover_entry_point_backends(
            expected_version="0.1.0",
            expected_abi=_native.ABI_VERSION,
            preferred_arch="sm_80",
        )
        is None
    )
    ep_120 = cuda_backend._discover_entry_point_backends(
        expected_version="0.1.0",
        expected_abi=_native.ABI_VERSION,
        preferred_arch="sm_120",
    )
    assert ep_120 is not None and ep_120.arch == "sm_120"
