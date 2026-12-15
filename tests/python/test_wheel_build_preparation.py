"""Exercise host dependency setup without network or system package mutations."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None,
    reason="manylinux preparation requires POSIX shell commands",
)


def _executable(path: Path, body: str) -> None:
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    path.chmod(0o755)


def _prepare(
    tmp_path: Path,
    *,
    cuda_repo: bool,
    enable_cuda: str = "ON",
    package_status: int = 0,
    nvprune_status: int = 0,
    receipt_status: int | None = None,
) -> subprocess.CompletedProcess[str]:
    project = tmp_path / "project with spaces"
    ci = project / "python/ci"
    ci.mkdir(parents=True)
    for name in ("prepare-wheel-build.sh", "install-ccache.sh"):
        shutil.copy2(ROOT / "python/ci" / name, ci / name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(bin_dir / "ccache", 'print("ccache version 4.14")\n')
    _executable(
        bin_dir / "dnf",
        """
        import fnmatch
        import json
        import os
        import sys
        from pathlib import Path

        args = sys.argv[1:]
        assert "install" in args
        packages = {arg for arg in args[args.index("install") + 1:]
                    if not arg.startswith("-")}
        if packages == {"cuda-nvprune-12-9"}:
            with Path(os.environ["TEST_DNF_CALLS"]).open("a") as stream:
                stream.write(json.dumps(sorted(packages)) + "\\n")
            sys.exit(int(os.environ["TEST_NVPRUNE_STATUS"]))
        assert packages == {"openssl-devel", "libarchive-devel"}
        repos = {"baseos", "appstream", "extras", "powertools"}
        if os.environ["TEST_CUDA_REPO"] == "1":
            repos.add("cuda-rhel8-x86_64")
        for index, arg in enumerate(args):
            if arg == "--disablerepo":
                patterns = args[index + 1].split(",")
            elif arg.startswith("--disablerepo="):
                patterns = arg.split("=", 1)[1].split(",")
            else:
                continue
            repos = {repo for repo in repos
                     if not any(fnmatch.fnmatchcase(repo, p) for p in patterns)}
        Path(os.environ["TEST_REPOS"]).write_text(json.dumps(sorted(repos)))
        if "cuda-rhel8-x86_64" in repos:
            sys.exit("NVIDIA metadata unavailable: HTTP 404")
        if not {"baseos", "appstream", "extras", "powertools"} <= repos:
            sys.exit("Required distribution repositories are unavailable")
        sys.exit(int(os.environ["TEST_PACKAGE_STATUS"]))
        """,
    )
    _executable(
        bin_dir / "python",
        """
        import os
        import shutil
        import sys
        from pathlib import Path

        with Path(os.environ["TEST_PYTHON_CALLS"]).open("a") as stream:
            stream.write(repr(sys.argv[1:]) + "\\n")
        if "record_wheel_toolchain" in sys.argv:
            sys.exit(int(os.environ["TEST_RECEIPT_STATUS"]))
        if sys.argv[1:3] == ["-m", "venv"]:
            target = Path(sys.argv[3]) / "bin/python"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(__file__, target)
        """,
    )
    result = subprocess.run(
        ["bash", str(ci / "prepare-wheel-build.sh")],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GENERATIVEQC_ENABLE_CUDA": enable_cuda,
            "CUDA_HOME": str(tmp_path / "absent-cuda"),
            "CCACHE_DIR": str(tmp_path / "ccache"),
            "GQC_WHEEL_SNAPSHOT_ID": "123-2" if receipt_status is not None else "",
            "TEST_RECEIPT_STATUS": str(receipt_status or 0),
            "TEST_CUDA_REPO": str(int(cuda_repo)),
            "TEST_PACKAGE_STATUS": str(package_status),
            "TEST_NVPRUNE_STATUS": str(nvprune_status),
            "TEST_REPOS": str(tmp_path / "repos.json"),
            "TEST_DNF_CALLS": str(tmp_path / "dnf-calls.jsonl"),
            "TEST_PYTHON_CALLS": str(tmp_path / "python-calls.txt"),
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    return result


@pytest.mark.parametrize("cuda_repo", [False, True])
def test_wheel_host_packages_do_not_require_cuda_repository(
    tmp_path: Path, cuda_repo: bool
) -> None:
    result = _prepare(tmp_path, cuda_repo=cuda_repo)
    assert result.returncode == 0, result.stdout + result.stderr
    assert set(json.loads((tmp_path / "repos.json").read_text())) == {
        "baseos",
        "appstream",
        "extras",
        "powertools",
    }
    calls = (tmp_path / "python-calls.txt").read_text()
    assert "scipy-openblas32==" in calls
    assert "resolve-openblas-wheel.py" in calls


def test_wheel_required_host_dependency_failure_stops_preparation(
    tmp_path: Path,
) -> None:
    result = _prepare(tmp_path, cuda_repo=True, package_status=42)
    assert result.returncode == 42, result.stdout + result.stderr
    assert not (tmp_path / "python-calls.txt").exists()


@pytest.mark.parametrize("receipt_status", [0, 17])
def test_optional_snapshot_receipt_never_masks_or_blocks_required_setup(
    tmp_path: Path, receipt_status: int
) -> None:
    result = _prepare(tmp_path, cuda_repo=True, receipt_status=receipt_status)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = (tmp_path / "python-calls.txt").read_text()
    assert "record_wheel_toolchain" in calls and "--profile" in calls
    assert "scipy-openblas32==" in calls and "resolve-openblas-wheel.py" in calls
    assert ("receipt unavailable" in result.stdout) == (receipt_status != 0)


@pytest.mark.parametrize("nvprune_status", [0, 1])
def test_optional_nvprune_install_never_blocks_wheel_preparation(
    tmp_path: Path, nvprune_status: int
) -> None:
    result = _prepare(tmp_path, cuda_repo=True, nvprune_status=nvprune_status)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = (tmp_path / "python-calls.txt").read_text()
    assert "scipy-openblas32==" in calls and "resolve-openblas-wheel.py" in calls
    assert ("Optional cuda-nvprune-12-9 unavailable" in result.stdout) == (
        nvprune_status != 0
    )


def test_optional_receipt_failure_does_not_hide_required_package_failure(
    tmp_path: Path,
) -> None:
    result = _prepare(tmp_path, cuda_repo=True, package_status=42, receipt_status=17)
    assert result.returncode == 42, result.stdout + result.stderr
    calls = (tmp_path / "python-calls.txt").read_text()
    assert "record_wheel_toolchain" in calls
    assert "scipy-openblas32==" not in calls


def test_cpu_wheel_preparation_skips_cuda_nvprune(tmp_path: Path) -> None:
    result = _prepare(
        tmp_path,
        cuda_repo=False,
        enable_cuda="OFF",
        nvprune_status=99,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "dnf-calls.jsonl").exists()
    calls = (tmp_path / "python-calls.txt").read_text()
    assert "scipy-openblas32==" in calls and "resolve-openblas-wheel.py" in calls
