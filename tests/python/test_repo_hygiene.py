"""Unit tests for tools/check_repo_hygiene.py."""

from __future__ import annotations

import gzip
import io
import lzma
import tarfile
from typing import TYPE_CHECKING

from tools import check_repo_hygiene as hygiene

if TYPE_CHECKING:
    from pathlib import Path


def test_allows_placeholder_paths_and_synthetic_gpu_uuids(tmp_path: Path) -> None:
    """Placeholder paths and zero-prefix synthetic GPU UUIDs must pass."""
    sample = tmp_path / "docs.md"
    sample.write_text(
        "Example Linux path: /home/user/project/build\n"
        "Example macOS path: /Users/example/work\n"
        r"Example Windows path: C:\Users\runner\repo" + "\n"
        "Synthetic UUID: GPU-00000000-0000-0000-0000-000000000001\n",
        encoding="utf-8",
    )

    assert hygiene.scan_file(sample, root=tmp_path) == []


def test_detects_local_home_paths_and_raw_gpu_uuids_in_plain_text(
    tmp_path: Path,
) -> None:
    """Non-placeholder home paths and real-looking GPU UUIDs must be flagged."""
    # Assemble synthetic negative test strings dynamically so this test file
    # itself satisfies the repository-hygiene scanner without exemptions.
    posix_path = "/" + "home/" + "researcher1/work/out.json"
    mac_path = "/" + "Users/" + "jdoe/codes/repo"
    win_path = "C:" + r"\\" + "Users" + r"\\" + "jdoe" + r"\\" + "codes"
    raw_uuid = "GPU-" + "12345678-1234-1234-1234-123456789abc"

    sample = tmp_path / "leak.json"
    sample.write_text(
        f'{{"posix": "{posix_path}"}}\n'
        f'{{"mac": "{mac_path}"}}\n'
        f'{{"win": "{win_path}"}}\n'
        f'{{"uuid": "{raw_uuid}"}}\n',
        encoding="utf-8",
    )

    findings = hygiene.scan_file(sample, root=tmp_path)
    assert [(f.line, f.rule) for f in findings] == [
        (1, "local-home-path"),
        (2, "local-home-path"),
        (3, "local-home-path"),
        (4, "raw-gpu-uuid"),
    ]


def test_detects_findings_inside_compressed_archives(tmp_path: Path) -> None:
    """Compressed .gz, .xz, and .tar.xz archives must be decompressed and audited."""
    gz_file = tmp_path / "log.txt.gz"
    with gzip.open(gz_file, "wb") as fh:
        fh.write(b"cwd=/" + b"home/" + b"someoneelse/run\n")

    xz_file = tmp_path / "record.json.xz"
    with lzma.open(xz_file, "wb") as fh:
        fh.write(b'{"gpu": "' + b"GPU-" + b'abcdef01-2345-6789-abcd-ef0123456789"}\n')

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
        payload = b"path=/" + b"Users/" + b"privateacct/tmp\n"
        info = tarfile.TarInfo(name="nested/report.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tar_xz = tmp_path / "bundle.tar.xz"
    with lzma.open(tar_xz, "wb") as fh:
        fh.write(tar_buf.getvalue())

    findings = hygiene.scan_paths([gz_file, xz_file, tar_xz], root=tmp_path)
    assert [(f.location, f.rule) for f in findings] == [
        ("bundle.tar.xz:nested/report.txt", "local-home-path"),
        ("log.txt.gz", "local-home-path"),
        ("record.json.xz", "raw-gpu-uuid"),
    ]


def test_skips_excluded_vendored_prefixes_and_binary_files(tmp_path: Path) -> None:
    """Excluded vendored paths and binary blobs must not produce false positives."""
    sample_path = "/" + "home/" + "realuser/"
    vendored = tmp_path / "upstream" / "vendor.txt"
    vendored.parent.mkdir(parents=True)
    vendored.write_text(f"{sample_path}vendor\n", encoding="utf-8")

    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\x00\x01" + sample_path.encode("utf-8") + b"bin\n")

    assert hygiene.scan_paths([vendored, binary], root=tmp_path) == []


def test_cli_exit_codes(tmp_path: Path) -> None:
    """CLI returns 0 on clean targets and 1 when findings exist."""
    clean = tmp_path / "clean.txt"
    clean.write_text("/home/user/ok\n", encoding="utf-8")
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("/" + "home/" + "realuser/notok\n", encoding="utf-8")

    assert hygiene.main(["--root", str(tmp_path), "clean.txt"]) == 0
    assert hygiene.main(["--root", str(tmp_path), "dirty.txt"]) == 1
