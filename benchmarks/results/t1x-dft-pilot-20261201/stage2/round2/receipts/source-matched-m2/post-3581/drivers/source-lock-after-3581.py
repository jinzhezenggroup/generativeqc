"""Create pinned source overlays for the post-#3581 build chain."""

from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def git(*args):
    return subprocess.check_output(("git", *args))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def tracked_archive(revision, destination):
    names = git("ls-tree", "-r", "--name-only", "-z", revision).decode().split("\0")
    if any(part.startswith(".env") for name in names for part in Path(name).parts):
        raise ValueError(f"unexpected dotenv file in {revision}")
    archived = destination / f"{revision}.tar.gz"
    with archived.open("xb") as output:
        subprocess.run(("git", "archive", "--format=tar.gz", revision), check=True, stdout=output)
    return archived


def native_inventory(archive, destination):
    destination.mkdir()
    manifest = {}
    subprocess.run(("tar", "-xzf", str(archive), "-C", str(destination)), check=True)
    for member in destination.rglob("*"):
        name = member.relative_to(destination)
        if any(part.startswith(".env") for part in name.parts) or member.is_symlink():
            raise ValueError(f"unexpected archive member: {name}")
        if member.is_file():
            manifest[str(name)] = [digest(member), bool(member.stat().st_mode & 0o111)]
    spec = importlib.util.spec_from_file_location(
        "source_identity_owner", destination / "tools/generate_build_identity.py"
    )
    identity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(identity)
    inputs = identity._inventory(destination, destination / "cmake/GenerativeQCSourceIdentity.json")
    return manifest, identity._source_identity(destination, inputs)


def main(bundle, work, template_path, pinned, fetch_receipt):
    bundle, work, template_path = map(Path, (bundle, work, template_path))
    template = json.loads(template_path.read_text())
    previous = template["revision"]
    _, master, candidate, tree = Path(pinned).read_text().split()
    fetched, fetch_head = Path(fetch_receipt).read_text().split()
    if master != fetch_head:
        raise ValueError("the rebase is not on the captured fetch head")
    parent_archive = tracked_archive(previous, work)
    parent_map, parent_identity = native_inventory(parent_archive, work / "old-candidate")
    if parent_identity != template["native_source_identity"]:
        raise ValueError("previous snapshot source identity could not be reproduced")
    for name, revision in (("m2-prime", master), ("c2-prime", candidate)):
        archive = tracked_archive(revision, work)
        files, identity = native_inventory(archive, work / name)
        patch = bundle / "patches" / f"{name}.patch"
        patch.write_bytes(git("diff", "--binary", "--no-ext-diff", previous, revision))
        actual_tree = git("rev-parse", f"{revision}^{{tree}}").decode().strip()
        if name == "c2-prime" and actual_tree != tree:
            raise ValueError("C2 prime tree differs from the verified resolution")
        contract = {
            "revision": revision, "tree": actual_tree, "fetch_utc": fetched,
            "source_archive_sha256": digest(archive), "native_source_identity": identity,
            "task_files": template["task_files"], "base_archive_sha256": digest(parent_archive),
            "overlay_sha256": digest(patch),
            "inventory_sha256": sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "changed_files": sum(parent_map.get(p) != value for p, value in files.items()),
            "removed_files": len(parent_map.keys() - files.keys()), "base_revision": previous,
            "protocol": template["protocol"],
        }
        target = bundle / "source-lock" / f"{name}.json"
        target.write_text(json.dumps(contract, indent=2) + "\n")
        print(revision, actual_tree, identity, flush=True)
        previous, parent_archive, parent_map = revision, archive, files


if __name__ == "__main__":
    main(*sys.argv[1:])
