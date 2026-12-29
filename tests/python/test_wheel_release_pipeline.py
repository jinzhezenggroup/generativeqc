"""Verify CPU/CUDA wheel metadata, payload verification, and tag release gates."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import pytest

from tools.publish_github_release import verify_checksum_file
from tools.verify_wheel_payload import verify_wheel
from tools.wheel_metadata import (
    parse_cmake_version,
    resolve_wheel_metadata,
    validate_release_tag,
)

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github/workflows/wheels.yml").read_text(encoding="utf-8")


def _job(name: str) -> str:
    body = WORKFLOW.split(f"\n  {name}:\n", 1)[1]
    return re.split(r"\n  [a-z_]+:\n", body, maxsplit=1)[0]


def _make_synthetic_wheel(
    dest: Path,
    *,
    version: str,
    requires_dist: list[str],
    include_force_so: bool = False,
    bundled_cuda_so: str | None = None,
    extra_padding: int = 0,
) -> Path:
    wheel_path = dest / f"generativeqc-{version}-py3-none-manylinux_2_28_x86_64.whl"
    dist_info = f"generativeqc-{version}.dist-info"
    metadata_lines = [
        "Metadata-Version: 2.4",
        "Name: generativeqc",
        f"Version: {version}",
        *[f"Requires-Dist: {req}" for req in requires_dist],
        "",
    ]
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(f"{dist_info}/METADATA", "\n".join(metadata_lines))
        for license_file in (
            "LICENSE",
            "LICENSES/implib-MIT.txt",
            "THIRD_PARTY_NOTICES.md",
        ):
            archive.writestr(
                f"{dist_info}/licenses/{license_file}",
                (ROOT / license_file).read_bytes(),
            )
        archive.writestr(
            "generativeqc/lib/libgenerativeqc.so",
            b"\x7fELF" + b"\x00" * extra_padding,
        )
        archive.writestr(
            f"generativeqc-{version}.data/scripts/generativeqc",
            b"\x7fELFlauncher",
        )
        archive.writestr("generativeqc/bin/generativeqc", b"\x7fELFcli")
        for header in ("generativeqc.h", "generated_method_ids.h"):
            archive.writestr(
                f"generativeqc_compiler/assets/include/generativeqc/{header}",
                (ROOT / "include/generativeqc" / header).read_bytes(),
            )
        for header in (
            "generativeqc.h",
            "generativeqc.hpp",
            "generated_method_ids.h",
            "ks_hessian.h",
        ):
            archive.writestr(
                f"generativeqc/include/generativeqc/{header}",
                (ROOT / "include/generativeqc" / header).read_bytes(),
            )
        if include_force_so:
            archive.writestr(
                "generativeqc/lib/libgenerativeqc_stationary_force.so",
                b"\x7fELFforce",
            )
        if bundled_cuda_so is not None:
            archive.writestr(f"generativeqc/lib/{bundled_cuda_so}", b"\x7fELFcuda")
    return wheel_path


def test_wheel_metadata_rejects_local_version_on_cpu_build() -> None:
    with pytest.raises(ValueError, match="CPU wheel builds must not set"):
        resolve_wheel_metadata(
            ROOT,
            env={
                "GENERATIVEQC_ENABLE_CUDA": "OFF",
                "GENERATIVEQC_WHEEL_LOCAL_VERSION": "cu129",
            },
        )


def test_wheel_metadata_validates_release_tag_against_cmake_version() -> None:
    base = parse_cmake_version(ROOT / "CMakeLists.txt")
    assert validate_release_tag(f"v{base}", ROOT) == base
    with pytest.raises(ValueError, match="must exactly match CMake project version"):
        validate_release_tag("v99.99.99", ROOT)


def test_verify_wheel_payload_enforces_cpu_and_cuda_boundaries(tmp_path: Path) -> None:
    base_version = parse_cmake_version(ROOT / "CMakeLists.txt")
    cpu_meta = resolve_wheel_metadata(ROOT, cuda=False)
    cuda_meta = resolve_wheel_metadata(ROOT, cuda=True)

    cpu_wheel = _make_synthetic_wheel(
        tmp_path,
        version=cpu_meta["version"],
        requires_dist=cpu_meta["dependencies"],
    )
    version, digest, size = verify_wheel(
        cpu_wheel,
        variant="cpu",
        repo_root=ROOT,
        max_bytes=104_857_600,
        check_elf=False,
    )
    assert version == base_version
    assert digest == hashlib.sha256(cpu_wheel.read_bytes()).hexdigest()
    assert size > 0

    checksum_file = cpu_wheel.with_name(f"{cpu_wheel.name}.sha256")
    checksum_file.write_text(f"{digest}  {cpu_wheel.name}\n", encoding="utf-8")
    assert verify_checksum_file(checksum_file) == [cpu_wheel]

    # CPU wheel carrying NVIDIA runtime dependencies or local version fails closed.
    bad_deps_dir = tmp_path / "bad_deps"
    bad_deps_dir.mkdir()
    bad_cpu_deps = _make_synthetic_wheel(
        bad_deps_dir,
        version=base_version,
        requires_dist=cuda_meta["dependencies"],
    )
    with pytest.raises(ValueError, match="must not declare NVIDIA runtime"):
        verify_wheel(bad_cpu_deps, variant="cpu", repo_root=ROOT, check_elf=False)

    # Oversized CPU wheel is rejected by the PyPI 100 MiB size cap.
    oversized_dir = tmp_path / "oversized"
    oversized_dir.mkdir()
    oversized = _make_synthetic_wheel(
        oversized_dir,
        version=base_version,
        requires_dist=cpu_meta["dependencies"],
        extra_padding=2048,
    )
    with pytest.raises(ValueError, match="exceeding the 1024-byte limit"):
        verify_wheel(
            oversized,
            variant="cpu",
            repo_root=ROOT,
            max_bytes=1024,
            check_elf=False,
        )

    # CUDA wheel requires +cu129, nvidia-* deps, stationary force DSO, and zero bundled CUDA DSOs.
    cuda_wheel = _make_synthetic_wheel(
        tmp_path,
        version=cuda_meta["version"],
        requires_dist=cuda_meta["dependencies"],
        include_force_so=True,
    )
    cuda_ver, _, _ = verify_wheel(
        cuda_wheel, variant="cuda", repo_root=ROOT, check_elf=False
    )
    assert cuda_ver == f"{base_version}+cu129"

    bundled_cuda = _make_synthetic_wheel(
        tmp_path,
        version=cuda_meta["version"],
        requires_dist=cuda_meta["dependencies"],
        include_force_so=True,
        bundled_cuda_so="libcublas.so.12",
    )
    with pytest.raises(ValueError, match="must not bundle CUDA provider DSOs"):
        verify_wheel(bundled_cuda, variant="cuda", repo_root=ROOT, check_elf=False)


@pytest.mark.parametrize(
    ("job_name", "dep_names"),
    [
        (
            "release_cpu_wheel",
            (
                "build_cpu_wheel",
                "build_cpu_wheel_aarch64",
                "build_cpu_wheel_macos_arm64",
                "build_cpu_wheel_windows_amd64",
            ),
        ),
        ("release_cuda_wheel", ("build_wheels",)),
        ("release_cuda_backends", ("build_cuda_backends",)),
        (
            "publish_pypi",
            (
                "build_cpu_wheel",
                "build_cpu_wheel_aarch64",
                "build_cpu_wheel_macos_arm64",
                "build_cpu_wheel_windows_amd64",
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("event", "ref", "dep_result", "expected"),
    [
        ("push", "refs/tags/v0.1.0", "success", True),
        ("push", "refs/heads/master", "success", False),
        ("workflow_dispatch", "refs/tags/v0.1.0", "success", False),
        ("pull_request", "refs/pull/1/merge", "success", False),
        ("schedule", "refs/heads/master", "success", False),
        ("push", "refs/tags/v0.1.0", "failure", False),
    ],
)
def test_wheel_release_and_pypi_admission_matrices(
    job_name: str,
    dep_names: tuple[str, ...],
    event: str,
    ref: str,
    dep_result: str,
    expected: bool,
) -> None:
    job = _job(job_name)
    expression = job.split("    if: >-\n", 1)[1].split("    runs-on:", 1)[0]
    values = {
        "github.event_name == 'push'": event == "push",
        "startsWith(github.ref, 'refs/tags/v')": ref.startswith("refs/tags/v"),
        **{
            f"needs.{dep_name}.result == 'success'": dep_result == "success"
            for dep_name in dep_names
        },
    }
    admitted = all(values[atom.strip()] for atom in expression.split("&&"))
    assert admitted is expected


def test_publish_pypi_uses_trusted_publishing_and_wheel_only_cpu_staging() -> None:
    job = _job("publish_pypi")
    assert "name: pypi" in job
    assert "id-token: write" in job
    assert "contents: read" in job
    assert "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086" in job
    assert "packages-dir: dist-pypi" in job
    assert "skip-existing: true" in job
    assert "--variant cpu" in job
    assert "--max-bytes 104857600" in job
    assert "--mode verify-tag-only" in job


def test_verify_wheel_payload_supports_macos_arm64_and_windows_amd64(
    tmp_path: Path,
) -> None:
    base_version = parse_cmake_version(ROOT / "CMakeLists.txt")
    cpu_meta = resolve_wheel_metadata(ROOT, cuda=False)
    dist_info = f"generativeqc-{base_version}.dist-info"
    metadata_lines = [
        "Metadata-Version: 2.4",
        "Name: generativeqc",
        f"Version: {base_version}",
        *[f"Requires-Dist: {req}" for req in cpu_meta["dependencies"]],
        "",
    ]

    def _write_common(archive: zipfile.ZipFile) -> None:
        archive.writestr(f"{dist_info}/METADATA", "\n".join(metadata_lines))
        for license_file in (
            "LICENSE",
            "LICENSES/implib-MIT.txt",
            "THIRD_PARTY_NOTICES.md",
        ):
            archive.writestr(
                f"{dist_info}/licenses/{license_file}",
                (ROOT / license_file).read_bytes(),
            )
        for header in ("generativeqc.h", "generated_method_ids.h"):
            archive.writestr(
                f"generativeqc_compiler/assets/include/generativeqc/{header}",
                (ROOT / "include/generativeqc" / header).read_bytes(),
            )
        for header in (
            "generativeqc.h",
            "generativeqc.hpp",
            "generated_method_ids.h",
            "ks_hessian.h",
        ):
            archive.writestr(
                f"generativeqc/include/generativeqc/{header}",
                (ROOT / "include/generativeqc" / header).read_bytes(),
            )

    mac_wheel = tmp_path / f"generativeqc-{base_version}-py3-none-macosx_14_0_arm64.whl"
    with zipfile.ZipFile(mac_wheel, "w") as archive:
        _write_common(archive)
        archive.writestr("generativeqc/lib/libgenerativeqc.dylib", b"\xcf\xfa\xed\xfe")
        archive.writestr(
            f"generativeqc-{base_version}.data/scripts/generativeqc",
            b"\xcf\xfa\xed\xfe",
        )
        archive.writestr("generativeqc/bin/generativeqc", b"\xcf\xfa\xed\xfe")
    mac_ver, _, _ = verify_wheel(
        mac_wheel, variant="cpu", repo_root=ROOT, check_elf=True
    )
    assert mac_ver == base_version

    win_wheel = tmp_path / f"generativeqc-{base_version}-py3-none-win_amd64.whl"
    with zipfile.ZipFile(win_wheel, "w") as archive:
        _write_common(archive)
        archive.writestr("generativeqc/bin/generativeqc.dll", b"MZ\x90\x00")
    win_ver, _, _ = verify_wheel(
        win_wheel, variant="cpu", repo_root=ROOT, check_elf=True
    )
    assert win_ver == base_version


def test_pass_job_disallows_all_skips_on_release_tag_pushes() -> None:
    """Guard against the GitHub Actions truthiness trap: `cond && '' || 'list'` always picks `'list'`."""
    pass_job = _job("pass")
    match = re.search(r"allowed-skips:\s*\$\{\{\s*(.+?)\s*\}\}", pass_job)
    assert match is not None
    expr = match.group(1)

    # Evaluate the GitHub Actions boolean short-circuit semantics directly:
    # `A && B || C` yields B when A is truthy and B is truthy, else C.
    pattern = re.fullmatch(
        r"!\(github\.event_name == 'push' && startsWith\(github\.ref, 'refs/tags/v'\)\) && '([^']+)' \|\| ''",
        expr,
    )
    assert pattern is not None, (
        f"Unexpected allowed-skips expression in wheels.yml pass job: {expr}"
    )
    non_tag_skips = pattern.group(1)
    assert non_tag_skips, "Non-tag allowed-skips list must be non-empty"

    def eval_gh_expr(event: str, ref: str) -> str:
        is_tag_push = event == "push" and ref.startswith("refs/tags/v")
        lhs = (not is_tag_push) and non_tag_skips
        return lhs or ""

    assert eval_gh_expr("push", "refs/tags/v0.1.1") == ""
    assert eval_gh_expr("pull_request", "refs/pull/1/merge") == non_tag_skips
    assert eval_gh_expr("push", "refs/heads/master") == non_tag_skips
    assert eval_gh_expr("workflow_dispatch", "refs/tags/v0.1.1") == non_tag_skips


def test_wheels_workflow_builds_and_releases_slim_cuda_hessian_backends() -> None:
    build_job = _job("build_cuda_backends")
    assert "startsWith(github.ref, 'refs/tags/v')" in build_job
    assert "github.event_name == 'workflow_dispatch'" in build_job
    assert "GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=" in build_job
    assert "GENERATIVEQC_HESSIAN_AOT_PROFILE=" in build_job
    assert "GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS=ON" in build_job
    for arch in ("sm_80", "sm_90", "sm_120"):
        assert f"arch: {arch}" in build_job
    assert "variant: standard" in build_job
    assert "variant: hessian-slim" in build_job
    assert "hessian_profile: slim" in build_job
    assert "tools/package_cuda_backend.py package" in build_job
    assert "openssl-devel libarchive-devel" in build_job
    assert "generative-compiler>=0.1.7" in build_job
    assert "-DCMAKE_MAKE_PROGRAM=/tmp/gqc-backend-venv/bin/ninja" in build_job

    windows_job = _job("build_cpu_wheel_windows_amd64")
    assert 'SCCACHE_IDLE_TIMEOUT: "0"' in windows_job
    assert "SCCACHE_IDLE_TIMEOUT=0" in windows_job

    release_job = _job("release_cuda_backends")
    assert "tools/package_cuda_backend.py manifest" in release_job
    assert "cuda-backends-manifest.json" in release_job
    assert 'item["hessian_aot_version"] == 2' in release_job
    assert 'item["hessian_aot_profile"] == "slim"' in release_job
    assert "tools/publish_github_release.py" in release_job


def test_workflow_job_env_forbids_disallowed_github_contexts() -> None:
    """GitHub Actions rejects `runner.*` and `steps.*` inside `jobs.<id>.env`."""
    yaml = pytest.importorskip("yaml")
    allowed_job_env_contexts = {
        "github",
        "needs",
        "strategy",
        "matrix",
        "vars",
        "secrets",
        "inputs",
    }
    workflows_dir = ROOT / ".github/workflows"
    for workflow_path in sorted(workflows_dir.glob("*.yml")):
        doc = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        for job_name, job in (doc.get("jobs") or {}).items():
            for env_key, env_val in (job.get("env") or {}).items():
                for expr in re.findall(r"\$\{\{(.*?)\}\}", str(env_val), re.DOTALL):
                    for match in re.finditer(
                        r"(?<![.\w])([a-zA-Z_][a-zA-Z0-9_]*)\s*\.", expr
                    ):
                        ctx = match.group(1)
                        assert ctx in allowed_job_env_contexts, (
                            f"{workflow_path.name}: jobs.{job_name}.env.{env_key} "
                            f"references disallowed context '{ctx}' in {{{{ {expr.strip()} }}}}"
                        )
