"""Idempotent Draft GitHub Release publisher and tag-integrity verifier.

Both ``ci.yml`` (native C++ CUDA CLI) and ``wheels.yml`` (CPU and CUDA Python
wheels) attach versioned artifacts to the same ``vX.Y.Z`` GitHub Release.
Because those workflows complete at different times, this script:

1. Refuses to mutate an already-published Release.
2. Verifies the pushed tag matches ``CMakeLists.txt`` (``vX.Y.Z``), points to a
   commit on ``origin/master`` history, and still resolves to the exact built
   commit on ``origin`` (protecting against moved or deleted tags).
3. Verifies every local checksum manifest before contacting GitHub.
4. Creates a Draft Release when none exists yet (recovering cleanly from a
   concurrent creation race), or uploads only missing assets to an existing
   Draft Release without ``--clobber``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    from wheel_metadata import parse_cmake_version
else:
    from .wheel_metadata import parse_cmake_version

# GitHub's Releases API rejects release bodies longer than 125,000 characters
# (HTTP 422). Leave headroom below the hard limit when falling back from
# ``gh release create --generate-notes`` (e.g. on an initial release covering
# thousands of PRs).
GITHUB_RELEASE_BODY_HARD_LIMIT = 125_000
MAX_RELEASE_NOTES_CHARS = 120_000
_TRUNCATION_NOTICE = (
    "\n\n---\n"
    "*(Release notes truncated to fit GitHub's 125,000-character body limit; "
    "see git history for the complete changelog.)*"
)


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=check,
        capture_output=True,
        text=True,
        input=input_text,
    )


def _is_body_too_long_error(error_output: str) -> bool:
    """Return True when ``gh release create`` failed due to GitHub's body limit."""
    lowered = error_output.lower()
    return "body is too long" in lowered or ("125000" in lowered and "body" in lowered)


def truncate_release_notes(
    notes: str,
    *,
    max_chars: int = MAX_RELEASE_NOTES_CHARS,
) -> str:
    """Truncate release notes cleanly at a line boundary within ``max_chars``."""
    if len(notes) <= max_chars:
        return notes
    budget = max_chars - len(_TRUNCATION_NOTICE)
    if budget <= 0:
        return _TRUNCATION_NOTICE.strip()[:max_chars]
    prefix = notes[:budget]
    last_newline = prefix.rfind("\n")
    if last_newline > 0:
        prefix = prefix[:last_newline]
    return f"{prefix.rstrip()}{_TRUNCATION_NOTICE}"


def _build_bounded_release_notes(*, tag: str, repo: str, sha: str) -> str:
    """Fetch GitHub-generated release notes and bound them below the 125k limit."""
    generated = _run(
        [
            "gh",
            "api",
            f"repos/{repo}/releases/generate-notes",
            "-X",
            "POST",
            "-f",
            f"tag_name={tag}",
            "-f",
            f"target_commitish={sha}",
        ],
        check=False,
    )
    if generated.returncode == 0 and generated.stdout.strip():
        try:
            payload = json.loads(generated.stdout)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            body = payload.get("body")
            if isinstance(body, str) and body.strip():
                return truncate_release_notes(body)

    short_sha = sha[:12] if sha else "unknown"
    return (
        f"Release {tag} (`{short_sha}`).\n\n"
        "Auto-generated release notes exceeded GitHub's 125,000-character body "
        "limit; see git history for the complete changelog."
    )


def verify_checksum_file(checksum_file: Path) -> list[Path]:
    """Verify every ``<sha256>  <filename>`` entry in ``checksum_file``."""
    if not checksum_file.is_file():
        msg = f"Checksum file not found: {checksum_file}"
        raise FileNotFoundError(msg)
    verified: list[Path] = []
    base_dir = checksum_file.parent
    for lineno, raw in enumerate(
        checksum_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            msg = f"Malformed checksum entry at {checksum_file}:{lineno}: {raw!r}"
            raise ValueError(msg)
        expected_digest, rel_name = parts[0].lower(), parts[1].strip()
        rel_name = rel_name.removeprefix("*")
        if len(expected_digest) != 64 or any(
            ch not in "0123456789abcdef" for ch in expected_digest
        ):
            msg = f"Invalid SHA-256 digest at {checksum_file}:{lineno}: {expected_digest!r}"
            raise ValueError(msg)
        rel_path = Path(rel_name)
        if rel_path.is_absolute() or ".." in rel_path.parts or len(rel_path.parts) != 1:
            msg = f"Checksum entry must name a sibling file, got {rel_name!r}"
            raise ValueError(msg)
        target = base_dir / rel_path.name
        if not target.is_file():
            msg = f"Checksummed file missing: {target}"
            raise FileNotFoundError(msg)
        with target.open("rb") as handle:
            actual_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual_digest != expected_digest:
            msg = (
                f"SHA-256 mismatch for {target.name}: "
                f"expected {expected_digest}, got {actual_digest}"
            )
            raise ValueError(msg)
        verified.append(target)
    if not verified:
        msg = f"Checksum file contains no entries: {checksum_file}"
        raise ValueError(msg)
    return verified


def verify_tag_and_commit(
    *,
    tag: str,
    ref: str,
    sha: str,
    cmake_lists: Path | None,
    require_master_ancestor: bool,
) -> None:
    """Verify tag spelling, master ancestry, and live remote tag commit identity."""
    if not tag.startswith("v"):
        msg = f"Release tag must start with 'v', got {tag!r}"
        raise ValueError(msg)
    expected_ref = f"refs/tags/{tag}"
    if ref != expected_ref:
        msg = f"Expected GITHUB_REF {expected_ref!r}, got {ref!r}"
        raise ValueError(msg)
    if cmake_lists is not None:
        cmake_version = parse_cmake_version(cmake_lists)
        if tag != f"v{cmake_version}":
            msg = f"Tag {tag} must exactly match CMake project version v{cmake_version}"
            raise ValueError(msg)

    if require_master_ancestor:
        fetch_master = _run(
            [
                "git",
                "fetch",
                "--no-tags",
                "origin",
                "master:refs/remotes/origin/master",
            ],
            check=False,
        )
        if fetch_master.returncode != 0:
            msg = f"Failed to fetch origin/master: {fetch_master.stderr.strip()}"
            raise RuntimeError(msg)
        ancestor = _run(
            ["git", "merge-base", "--is-ancestor", sha, "origin/master"],
            check=False,
        )
        if ancestor.returncode != 0:
            msg = "Release tag must point to a commit on master"
            raise RuntimeError(msg)

    fetch_tag = _run(["git", "fetch", "--no-tags", "origin", ref], check=False)
    if fetch_tag.returncode != 0:
        msg = f"Release tag {ref} could not be fetched from origin"
        raise RuntimeError(msg)
    current_tag_commit = _run(
        ["git", "rev-parse", "FETCH_HEAD^{commit}"],
    ).stdout.strip()
    built_commit = _run(
        ["git", "rev-parse", f"{sha}^{{commit}}"],
    ).stdout.strip()
    if current_tag_commit != built_commit:
        msg = (
            "Release tag moved after this artifact was built "
            f"(built {built_commit}, remote tag now {current_tag_commit})"
        )
        raise RuntimeError(msg)


def _view_release(tag: str, repo: str) -> dict[str, Any] | None:
    result = _run(
        [
            "gh",
            "release",
            "view",
            tag,
            "--repo",
            repo,
            "--json",
            "isDraft,assets",
        ],
        check=False,
    )
    if result.returncode != 0:
        return None
    payload = result.stdout.strip()
    if not payload:
        return {"isDraft": False, "assets": []}
    data = json.loads(payload)
    if not isinstance(data, dict):
        msg = f"Unexpected gh release view JSON payload: {payload!r}"
        raise TypeError(msg)
    return data


def _upload_missing_to_draft(
    *,
    tag: str,
    repo: str,
    release: dict[str, Any],
    assets: list[Path],
) -> None:
    existing_names = {
        str(entry["name"])
        for entry in release.get("assets", [])
        if isinstance(entry, dict) and "name" in entry
    }
    missing = [asset for asset in assets if asset.name not in existing_names]
    if not missing:
        print(
            f"All assets are already attached to draft Release {tag}; "
            "leaving existing assets unchanged."
        )
        return
    upload = _run(
        [
            "gh",
            "release",
            "upload",
            tag,
            "--repo",
            repo,
            *[str(asset) for asset in missing],
        ],
        check=False,
    )
    if upload.returncode != 0:
        msg = (
            f"Failed to upload assets to draft Release {tag}: "
            f"{upload.stderr.strip() or upload.stdout.strip()}"
        )
        raise RuntimeError(msg)
    names = ", ".join(asset.name for asset in missing)
    print(f"Uploaded assets to draft Release {tag}: {names}")


def publish_draft_release(
    *,
    tag: str,
    ref: str,
    repo: str,
    sha: str,
    assets: list[Path],
    checksum_files: list[Path],
    cmake_lists: Path | None,
    require_master_ancestor: bool,
) -> int:
    """Create a Draft Release or attach missing verified assets without overwriting."""
    for checksum_file in checksum_files:
        verify_checksum_file(checksum_file)

    seen_names: set[str] = set()
    for asset in assets:
        if not asset.is_file():
            msg = f"Release asset does not exist: {asset}"
            raise FileNotFoundError(msg)
        if asset.name in seen_names:
            msg = f"Duplicate release asset filename: {asset.name}"
            raise ValueError(msg)
        seen_names.add(asset.name)
    if not assets:
        msg = "At least one --asset must be provided"
        raise ValueError(msg)

    existing = _view_release(tag, repo)
    if existing is not None and not existing.get("isDraft", False):
        print(
            f"Release {tag} is already published; leaving it and its assets unchanged."
        )
        return 0

    verify_tag_and_commit(
        tag=tag,
        ref=ref,
        sha=sha,
        cmake_lists=cmake_lists,
        require_master_ancestor=require_master_ancestor,
    )

    if existing is None:
        create = _run(
            [
                "gh",
                "release",
                "create",
                tag,
                "--repo",
                repo,
                "--draft",
                "--verify-tag",
                "--generate-notes",
                *[str(asset) for asset in assets],
            ],
            check=False,
        )
        if create.returncode == 0:
            names = ", ".join(asset.name for asset in assets)
            print(f"Created draft Release {tag} with assets: {names}")
            return 0
        # Recover cleanly if a sibling workflow created the Release concurrently.
        existing = _view_release(tag, repo)
        if existing is None:
            error_detail = create.stderr.strip() or create.stdout.strip()
            if _is_body_too_long_error(error_detail):
                bounded_notes = _build_bounded_release_notes(
                    tag=tag,
                    repo=repo,
                    sha=sha,
                )
                create = _run(
                    [
                        "gh",
                        "release",
                        "create",
                        tag,
                        "--repo",
                        repo,
                        "--draft",
                        "--verify-tag",
                        "--title",
                        tag,
                        "--notes-file",
                        "-",
                        *[str(asset) for asset in assets],
                    ],
                    check=False,
                    input_text=bounded_notes,
                )
                if create.returncode == 0:
                    names = ", ".join(asset.name for asset in assets)
                    print(
                        f"Created draft Release {tag} with bounded release notes "
                        f"and assets: {names}"
                    )
                    return 0
                # Re-check in case a sibling workflow created the Draft during retry.
                existing = _view_release(tag, repo)
                if existing is None:
                    retry_detail = create.stderr.strip() or create.stdout.strip()
                    msg = f"Failed to create draft Release {tag}: {retry_detail}"
                    raise RuntimeError(msg)
            else:
                msg = f"Failed to create draft Release {tag}: {error_detail}"
                raise RuntimeError(msg)
        if not existing.get("isDraft", False):
            print(
                f"Release {tag} is already published; "
                "leaving it and its assets unchanged."
            )
            return 0

    _upload_missing_to_draft(tag=tag, repo=repo, release=existing, assets=assets)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently create/update a Draft GitHub Release or verify a release tag."
    )
    parser.add_argument(
        "--mode",
        choices=("draft-release", "verify-tag-only"),
        default="draft-release",
        help="Publish assets to a Draft Release or only verify tag/commit integrity.",
    )
    parser.add_argument("--tag", default=os.environ.get("GITHUB_REF_NAME", ""))
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument(
        "--cmake-lists",
        type=Path,
        default=Path("CMakeLists.txt"),
        help="Path to CMakeLists.txt for vX.Y.Z version verification.",
    )
    parser.add_argument(
        "--skip-master-ancestor-check",
        action="store_true",
        help="Skip fetching origin/master when the caller already verified ancestry.",
    )
    parser.add_argument(
        "--checksum-file",
        action="append",
        type=Path,
        default=[],
        help="SHA-256 checksum file to validate before publishing (repeatable).",
    )
    parser.add_argument(
        "--asset",
        action="append",
        type=Path,
        default=[],
        help="Asset file to attach to the Draft Release (repeatable).",
    )
    args = parser.parse_args(argv)

    try:
        if args.mode == "verify-tag-only":
            for checksum_file in args.checksum_file:
                verify_checksum_file(checksum_file)
            verify_tag_and_commit(
                tag=args.tag,
                ref=args.ref,
                sha=args.sha,
                cmake_lists=args.cmake_lists,
                require_master_ancestor=not args.skip_master_ancestor_check,
            )
            print(f"Verified release tag {args.tag} at {args.sha}")
            return 0

        if not args.repo:
            msg = "Missing --repo / GITHUB_REPOSITORY"
            raise ValueError(msg)
        return publish_draft_release(
            tag=args.tag,
            ref=args.ref,
            repo=args.repo,
            sha=args.sha,
            assets=args.asset,
            checksum_files=args.checksum_file,
            cmake_lists=args.cmake_lists,
            require_master_ancestor=not args.skip_master_ancestor_check,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"::error::{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
