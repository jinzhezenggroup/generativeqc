"""Verify the staged task bytes and extract the pinned source archive (run on qz CPU)."""

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    contract = json.loads((ROOT / "source.json").read_text())
    for name, expected in {**contract["task_files"], "source.tar.gz": contract["source_archive_sha256"]}.items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"staged bytes differ: {name}")
    SOURCE.mkdir()
    with tarfile.open(ROOT / "source.tar.gz") as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts
            if Path(member.name).is_absolute() or any(
                p == ".." or p == ".env" or p.startswith((".env.", "._")) for p in parts
            ):
                raise ValueError(f"unexpected archive member: {member.name}")
        archive.extractall(SOURCE, filter="data")
    spec = importlib.util.spec_from_file_location("identity", SOURCE / "tools/generate_build_identity.py")
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    identity = owner._source_identity(
        SOURCE, owner._inventory(SOURCE, SOURCE / "cmake/GenerativeQCSourceIdentity.json")
    )
    if identity != contract["native_source_identity"]:
        raise ValueError("extracted native identity differs from the pinned revision")
    (ROOT / "staged.json").write_text(
        json.dumps({"status": "verified", "native_source_identity": identity}, indent=2) + "\n"
    )
    print("STAGED", identity)


if __name__ == "__main__":
    main()
