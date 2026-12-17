"""Unit tests for repository portability and privacy hygiene checks."""

from __future__ import annotations

import gzip
import lzma
from typing import TYPE_CHECKING

import pytest

from tools.check_repo_hygiene import check_repository, scan_path, scan_text

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "sample",
    [
        "/" + "home/alice/project/file.py",
        "/" + "Users/alice/project/file.py",
        "C:/" + "Users/alice/worktree/file.py",
        "D:\\" + r"Users\alice\worktree\file.py",
    ],
)
def test_rejects_machine_local_user_paths(sample: str) -> None:
    findings = scan_text(sample, "sample.txt")
    assert any("machine-local user path" in item for item in findings)


@pytest.mark.parametrize(
    "sample",
    [
        "/home/user/project/file.py",
        "/home/private/project/file.py",
        "tests/data/xc/boundary/sample.json",
    ],
)
def test_allows_placeholder_and_repo_relative_paths(sample: str) -> None:
    assert scan_text(sample, "sample.txt") == []


def test_rejects_raw_gpu_uuid_and_allows_synthetic_placeholder() -> None:
    real_like = "GPU-" + "12345678-9abc-def0-1234-56789abcdef0"
    synthetic = "GPU-00000000-0000-0000-0000-000000000001"
    findings = scan_text(real_like, "record.json")
    assert any("raw hardware GPU UUID" in item for item in findings)
    assert scan_text(synthetic, "record.json") == []


def test_scans_compressed_archives(tmp_path: Path) -> None:
    gz_file = tmp_path / "record.json.gz"
    gz_file.write_bytes(
        gzip.compress(('{"path": "/' + 'home/alice/work/a.json"}').encode())
    )
    xz_file = tmp_path / "record.json.xz"
    xz_file.write_bytes(
        lzma.compress(
            ('{"uuid": "GPU-' + '12345678-9abc-def0-1234-56789abcdef0"}').encode()
        )
    )
    assert scan_path(gz_file, "record.json.gz")
    assert scan_path(xz_file, "record.json.xz")
    assert len(check_repository(tmp_path, ["record.json.gz", "record.json.xz"])) == 2
