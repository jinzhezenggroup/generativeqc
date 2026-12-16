"""Exercise publishing guards without creating a tag, Release, or network request."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _release_job() -> str:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    return workflow.split("  native-cli-release:\n", 1)[1].split("\n  pass:", 1)[0]


@pytest.mark.parametrize(
    ("event", "ref", "cuda", "artifact", "expected"),
    [
        ("push", "refs/tags/v0.1.0", "success", "success", True),
        ("push", "refs/heads/master", "success", "success", False),
        ("workflow_dispatch", "refs/tags/v0.1.0", "success", "success", False),
        ("workflow_dispatch", "refs/heads/master", "success", "success", False),
        ("pull_request", "refs/pull/1/merge", "success", "success", False),
        (
            "merge_group",
            "refs/heads/gh-readonly-queue/master/pr-1",
            "success",
            "success",
            False,
        ),
        ("schedule", "refs/heads/master", "success", "success", False),
        ("push", "refs/tags/v0.1.0", "failure", "success", False),
        ("push", "refs/tags/v0.1.0", "success", "failure", False),
    ],
)
def test_release_admission_matrix(
    event: str, ref: str, cuda: str, artifact: str, expected: bool
) -> None:
    expression = _release_job().split("    if: >-\n", 1)[1].split("    runs-on:", 1)[0]
    # Interpret the actual conjunction rather than duplicate its expected shape.
    # Unknown expressions fail so a workflow change cannot silently escape this matrix.
    values = {
        "github.event_name == 'push'": event == "push",
        "startsWith(github.ref, 'refs/tags/v')": ref.startswith("refs/tags/v"),
        "needs.cuda-compile.result == 'success'": cuda == "success",
        "needs.native-cli-artifact.result == 'success'": artifact == "success",
    }
    conditions = [values[atom.strip()] for atom in expression.split("&&")]
    admitted = all(conditions)
    assert admitted is expected


@pytest.mark.parametrize(
    (
        "current_commit",
        "release_state",
        "missing_tag",
        "master_ancestor",
        "expected",
        "expected_gh_action",
    ),
    [
        # Fresh tag on master -> creates Draft Release with both assets.
        ("a" * 40, "none", False, True, 0, "create"),
        # Concurrent sibling created Draft Release first -> falls back to upload.
        ("a" * 40, "create_race", False, True, 0, "upload"),
        # Existing Draft Release without our assets -> uploads missing assets only.
        ("a" * 40, "draft_empty", False, True, 0, "upload"),
        # Existing Draft Release already containing our assets -> no-op.
        ("a" * 40, "draft_complete", False, True, 0, None),
        # Already-published Release -> never modified even if tag moved.
        ("b" * 40, "published", False, True, 0, None),
        # Moved tag -> fails closed before creating/uploading.
        ("b" * 40, "none", False, True, 1, None),
        # Deleted/missing tag -> fails closed.
        ("a" * 40, "none", True, True, 1, None),
        # Commit outside origin/master history -> fails closed.
        ("a" * 40, "none", False, False, 1, None),
    ],
)
def test_publisher_rechecks_tag_and_never_overwrites(
    tmp_path: Path,
    current_commit: str,
    release_state: str,
    missing_tag: bool,
    master_ancestor: bool,
    expected: int,
    expected_gh_action: str | None,
) -> None:
    job = _release_job()
    assert "python3 tools/publish_github_release.py" in job
    assert "--mode draft-release" in job

    (tmp_path / "CMakeLists.txt").write_text(
        "project(GenerativeQC VERSION 0.1.0 LANGUAGES CXX)\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = bin_dir / "git"
    git.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$GIT_CALLS"\n'
        'if [ "$1" = fetch ]; then\n'
        '  if [ "$4" = "master:refs/remotes/origin/master" ]; then exit 0; fi\n'
        '  [ "$MISSING_TAG" = 0 ]; exit $?\n'
        "fi\n"
        'if [ "$1" = merge-base ]; then [ "$MASTER_ANCESTOR" = 1 ]; exit $?; fi\n'
        'if [ "$1" = rev-parse ]; then\n'
        '  if [ "$2" = "FETCH_HEAD^{commit}" ]; then printf "%s\\n" "$CURRENT_TAG_COMMIT";\n'
        '  else printf "%s\\n" "$GITHUB_SHA"; fi; exit 0\n'
        "fi\nexit 90\n",
        encoding="utf-8",
    )
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2" = "release view" ]; then\n'
        '  case "$RELEASE_STATE" in\n'
        "    none) exit 1 ;;\n"
        "    create_race)\n"
        '      if [ -f "$RACE_FLAG" ]; then\n'
        "        printf '%s\\n' '{\"isDraft\":true,\"assets\":[]}'\n"
        "        exit 0\n"
        "      fi\n"
        "      exit 1 ;;\n"
        '    draft_empty) printf \'%s\\n\' \'{"isDraft":true,"assets":[{"name":"other.whl"}]}\'; exit 0 ;;\n'
        '    draft_complete) printf \'%s\\n\' \'{"isDraft":true,"assets":[{"name":"fixture.tar.gz"},{"name":"SHA256SUMS"}]}\'; exit 0 ;;\n'
        "    published) printf '%s\\n' '{\"isDraft\":false,\"assets\":[]}'; exit 0 ;;\n"
        "  esac\n"
        "fi\n"
        'if [ "$1 $2" = "release create" ]; then\n'
        '  if [ "$RELEASE_STATE" = "create_race" ]; then\n'
        '    touch "$RACE_FLAG"\n'
        '    echo "already exists" >&2\n'
        "    exit 1\n"
        "  fi\n"
        '  printf "%s\\n" "$*" > "$PUBLISH_CALL"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1 $2" = "release upload" ]; then\n'
        '  printf "%s\\n" "$*" > "$UPLOAD_CALL"\n'
        "  exit 0\n"
        "fi\n"
        "exit 91\n",
        encoding="utf-8",
    )
    git.chmod(0o755)
    gh.chmod(0o755)
    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "fixture.tar.gz"
    archive.write_bytes(b"synthetic distribution fixture")
    checksum = dist / "SHA256SUMS"
    checksum.write_text(
        f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n",
        encoding="utf-8",
    )
    publish_call = tmp_path / "publish.txt"
    upload_call = tmp_path / "upload.txt"
    git_calls = tmp_path / "git.txt"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GITHUB_REF": "refs/tags/v0.1.0",
        "GITHUB_REF_NAME": "v0.1.0",
        "GITHUB_REPOSITORY": "example/fixture",
        "GITHUB_SHA": "a" * 40,
        "CURRENT_TAG_COMMIT": current_commit,
        "MISSING_TAG": str(int(missing_tag)),
        "MASTER_ANCESTOR": str(int(master_ancestor)),
        "RELEASE_STATE": release_state,
        "RACE_FLAG": str(tmp_path / "race.flag"),
        "PUBLISH_CALL": str(publish_call),
        "UPLOAD_CALL": str(upload_call),
        "GIT_CALLS": str(git_calls),
    }
    result = subprocess.run(
        [
            "python3",
            str(ROOT / "tools/publish_github_release.py"),
            "--mode",
            "draft-release",
            "--checksum-file",
            str(checksum),
            "--asset",
            str(archive),
            "--asset",
            str(checksum),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    assert publish_call.exists() is (expected_gh_action == "create")
    assert upload_call.exists() is (expected_gh_action == "upload")
    if expected_gh_action == "create":
        cmd = publish_call.read_text(encoding="utf-8")
        assert "--draft" in cmd
        assert "--verify-tag" in cmd
    elif expected_gh_action == "upload":
        cmd = upload_call.read_text(encoding="utf-8")
        assert "--clobber" not in cmd
        assert "fixture.tar.gz" in cmd and "SHA256SUMS" in cmd
    if release_state == "published":
        assert not git_calls.exists()
    elif not missing_tag and master_ancestor:
        assert "fetch --no-tags origin refs/tags/v0.1.0" in git_calls.read_text()
        assert "rev-parse FETCH_HEAD^{commit}" in git_calls.read_text()
        if current_commit != "a" * 40:
            assert "Release tag moved" in result.stdout


def test_truncate_release_notes_respects_limit_and_line_boundaries() -> None:
    from tools.publish_github_release import (
        GITHUB_RELEASE_BODY_HARD_LIMIT,
        MAX_RELEASE_NOTES_CHARS,
        truncate_release_notes,
    )

    short = "## What's Changed\n* Fix A\n* Fix B\n"
    assert truncate_release_notes(short) == short

    # Build >125k release notes with distinct lines and verify clean truncation.
    lines = [f"* PR #{idx}: Improve solver path {idx}" for idx in range(5000)]
    oversized = "## What's Changed\n" + "\n".join(lines) + "\n"
    assert len(oversized) > GITHUB_RELEASE_BODY_HARD_LIMIT

    bounded = truncate_release_notes(oversized)
    assert len(bounded) <= MAX_RELEASE_NOTES_CHARS
    assert len(bounded) < GITHUB_RELEASE_BODY_HARD_LIMIT
    assert "truncated to fit GitHub's 125,000-character body limit" in bounded
    # The kept prefix must end on a complete bullet line rather than mid-line.
    kept_prefix = bounded.split("\n\n---\n", 1)[0]
    assert kept_prefix.endswith(tuple(lines))


@pytest.mark.parametrize("generate_notes_api_ok", [True, False])
def test_publisher_falls_back_to_bounded_notes_on_body_limit(
    tmp_path: Path,
    generate_notes_api_ok: bool,
) -> None:
    """HTTP 422 body-too-long from --generate-notes retries cleanly via --notes-file -."""
    (tmp_path / "CMakeLists.txt").write_text(
        "project(GenerativeQC VERSION 0.1.0 LANGUAGES CXX)\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = bin_dir / "git"
    git.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = fetch ]; then exit 0; fi\n'
        'if [ "$1" = merge-base ]; then exit 0; fi\n'
        'if [ "$1" = rev-parse ]; then printf "%s\\n" "$GITHUB_SHA"; exit 0; fi\n'
        "exit 90\n",
        encoding="utf-8",
    )
    gh = bin_dir / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2" = "release view" ]; then exit 1; fi\n'
        'if [ "$1" = "api" ]; then\n'
        '  if [ "$GENERATE_NOTES_API_OK" = "1" ]; then\n'
        '    python3 -c \'import json; print(json.dumps({"body": "\\n".join(f"* PR #{i}: change" for i in range(9000))}))\'\n'
        "    exit 0\n"
        "  fi\n"
        '  echo "HTTP 500: upstream error" >&2\n'
        "  exit 1\n"
        "fi\n"
        'if [ "$1 $2" = "release create" ]; then\n'
        '  case " $* " in\n'
        '    *" --generate-notes "*)\n'
        '      echo "HTTP 422: Validation Failed: body is too long (maximum is 125000 characters)" >&2\n'
        "      exit 1\n"
        "      ;;\n"
        '    *" --notes-file - "*)\n'
        '      printf "%s\\n" "$*" > "$PUBLISH_CALL"\n'
        '      cat > "$CAPTURED_NOTES"\n'
        "      exit 0\n"
        "      ;;\n"
        "  esac\n"
        "fi\n"
        "exit 91\n",
        encoding="utf-8",
    )
    git.chmod(0o755)
    gh.chmod(0o755)

    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "fixture.tar.gz"
    archive.write_bytes(b"synthetic distribution fixture")
    checksum = dist / "SHA256SUMS"
    checksum.write_text(
        f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n",
        encoding="utf-8",
    )
    publish_call = tmp_path / "publish.txt"
    captured_notes = tmp_path / "notes.txt"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GITHUB_REF": "refs/tags/v0.1.0",
        "GITHUB_REF_NAME": "v0.1.0",
        "GITHUB_REPOSITORY": "example/fixture",
        "GITHUB_SHA": "a" * 40,
        "GENERATE_NOTES_API_OK": str(int(generate_notes_api_ok)),
        "PUBLISH_CALL": str(publish_call),
        "CAPTURED_NOTES": str(captured_notes),
    }
    result = subprocess.run(
        [
            "python3",
            str(ROOT / "tools/publish_github_release.py"),
            "--mode",
            "draft-release",
            "--checksum-file",
            str(checksum),
            "--asset",
            str(archive),
            "--asset",
            str(checksum),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cmd = publish_call.read_text(encoding="utf-8")
    assert "--draft" in cmd
    assert "--verify-tag" in cmd
    assert "--title v0.1.0" in cmd
    assert "--notes-file -" in cmd
    notes = captured_notes.read_text(encoding="utf-8")
    assert len(notes) <= 120_000
    if generate_notes_api_ok:
        assert "* PR #0: change" in notes
        assert "truncated to fit GitHub's 125,000-character body limit" in notes
    else:
        assert "Release v0.1.0" in notes
        assert "125,000-character body limit" in notes


def _named_job(name: str) -> str:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    body = workflow.split(f"\n  {name}:\n", 1)[1]
    parts = body.split("\n  ", 1)
    # Stop at the next top-level job definition (2-space indented key ending with ':').
    lines = body.splitlines()
    collected: list[str] = []
    for line in lines:
        if line.startswith("  ") and not line.startswith("   ") and line.endswith(":"):
            break
        collected.append(line)
    _ = parts
    return "\n".join(collected)


def test_multiarch_native_cli_targets_align_with_cuda_wheel_matrix() -> None:
    """Tagged CLI builds cover sm_80 (+PTX), sm_90, and sm_120 like the CUDA wheel."""
    from tools.ci_select_wheel_matrix import FULL_ARCHITECTURES

    multiarch_job = _named_job("native-cli-multiarch-artifact")
    assert 'cuda_arch: "80"' in multiarch_job
    assert 'cuda_arch: "90-real"' in multiarch_job
    assert "artifact_arch: sm80" in multiarch_job
    assert "artifact_arch: sm90-real" in multiarch_job
    assert "aot_profile: portable" in multiarch_job
    # Together with native-cli-artifact (120), the CLI targets cover every
    # compute capability in the full CUDA wheel matrix.
    wheel_majors = {arch.split("-", 1)[0] for arch in FULL_ARCHITECTURES.split(";")}
    assert wheel_majors == {"80", "90", "120"}


@pytest.mark.parametrize(
    ("event", "ref", "cuda", "artifact", "expected"),
    [
        ("push", "refs/tags/v0.1.0", "success", "success", True),
        ("push", "refs/heads/master", "success", "success", False),
        ("workflow_dispatch", "refs/tags/v0.1.0", "success", "success", False),
        ("pull_request", "refs/pull/1/merge", "success", "success", False),
        (
            "merge_group",
            "refs/heads/gh-readonly-queue/master/pr-1",
            "success",
            "success",
            False,
        ),
        ("schedule", "refs/heads/master", "success", "success", False),
        ("push", "refs/tags/v0.1.0", "failure", "success", False),
        ("push", "refs/tags/v0.1.0", "success", "failure", False),
    ],
)
def test_multiarch_native_cli_release_admission_matrix(
    event: str,
    ref: str,
    cuda: str,
    artifact: str,
    expected: bool,
) -> None:
    job = _named_job("native-cli-multiarch-release")
    assert "needs: [cuda-compile, native-cli-multiarch-artifact]" in job
    assert "python3 tools/publish_github_release.py" in job
    assert "--mode draft-release" in job
    assert "generativeqc-native-cli-cuda12.9-sm80-" in job
    assert "generativeqc-native-cli-cuda12.9-sm90-real-" in job
    expression = job.split("    if: >-\n", 1)[1].split("    runs-on:", 1)[0]
    values = {
        "github.event_name == 'push'": event == "push",
        "startsWith(github.ref, 'refs/tags/v')": ref.startswith("refs/tags/v"),
        "needs.cuda-compile.result == 'success'": cuda == "success",
        "needs.native-cli-multiarch-artifact.result == 'success'": artifact
        == "success",
    }
    admitted = all(values[atom.strip()] for atom in expression.split("&&"))
    assert admitted is expected
