"""Record a clean diagnostic branch as a checked incremental build overlay."""

import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_identity(source):
    manifest = source / "cmake/GenerativeQCSourceIdentity.json"
    payload = json.loads(manifest.read_text())
    if payload["schema_version"] != 1:
        raise ValueError("unknown native identity schema")
    paths = {manifest, *(source / name for name in payload["files"])}
    for group in payload["recursive_groups"]:
        for pattern in group["patterns"]:
            paths.update(path for path in (source / group["root"]).rglob(pattern)
                         if path.is_file())
    lines = []
    for path in sorted(paths):
        relative = path.relative_to(source)
        if any(part.startswith(".env") for part in relative.parts):
            raise ValueError("dotenv filenames are forbidden in a build inventory")
        lines.append(f"{relative.as_posix()}:{sha(path)}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def main():
    source, base_lock, output = map(Path, sys.argv[1:4])
    label, fetched = sys.argv[4:]
    if not re.fullmatch("[a-z0-9-]+", label):
        raise ValueError(f"invalid diagnostic label: {label}")
    if git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("commit and verify the exact diagnostic sources before staging")
    base = json.loads(base_lock.read_text())
    revision = git(source, "rev-parse", "HEAD").decode().strip()
    root_revision = base["revision"]
    names = git(source, "diff", "--name-only", "-z", root_revision, revision).split(b"\0")
    if any(any(part.startswith(b".env") for part in value.split(b"/")) for value in names):
        raise ValueError("dotenv filenames are forbidden in build overlays")
    patch = output / "patches" / f"{label}.patch"
    lock = output / "source-lock" / f"{label}.json"
    for path in (patch, lock):
        path.parent.mkdir(parents=True, exist_ok=True)
    patch.write_bytes(git(source, "diff", "--binary", root_revision, revision))
    payload = {**base, "revision": revision, "tree": git(source, "rev-parse", "HEAD^{tree}").decode().strip(),
               "base_revision": root_revision, "fetch_utc": fetched,
               "overlay_sha256": sha(patch), "native_source_identity": source_identity(source)}
    lock.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("revision", "native_source_identity", "overlay_sha256")}))


if __name__ == "__main__":
    main()
