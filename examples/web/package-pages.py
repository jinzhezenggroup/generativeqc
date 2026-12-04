"""Package a built workbench for Cloudflare Pages without rebuilding WASM."""

import argparse
import base64
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryFile

PART_BYTES = 16 * 1024 * 1024


def package(site: Path, output: Path) -> None:
    """Write a fresh Pages directory with immutable, integrity-checked shards."""
    site, output = site.resolve(), output.resolve()
    if output.is_relative_to(site):
        raise ValueError("Pages output must be outside the input site")
    binary = site / "generativeqc_web.wasm"
    glue = site / "generativeqc_web.mjs"
    size = binary.stat().st_size
    glue_bytes = glue.read_bytes()
    with binary.open("rb") as source, TemporaryFile() as compressed:
        with gzip.GzipFile(
            fileobj=compressed, mode="wb", compresslevel=6, mtime=0
        ) as gzip_stream:
            shutil.copyfileobj(source, gzip_stream)
        if not 0 < compressed.tell() <= 64 * PART_BYTES:
            raise ValueError("WASM package exceeds the manifest's 64-part limit")
        compressed.seek(0)
        # Immutable paths must identify both the served gzip WASM payload and
        # its paired Emscripten JS glue so deployments never mix versions.
        hasher = hashlib.sha256()
        while chunk := compressed.read(1024 * 1024):
            hasher.update(chunk)
        hasher.update(b"\0glue\0")
        hasher.update(glue_bytes)
        version = hasher.hexdigest()
        compressed.seek(0)
        # A fresh directory avoids including obsolete versions or upload state.
        shutil.copytree(site, output, ignore=shutil.ignore_patterns(binary.name))
        shard_dir = output / "engine" / version
        shard_dir.mkdir(parents=True)
        (shard_dir / glue.name).write_bytes(glue_bytes)
        parts = []
        while payload := compressed.read(PART_BYTES):
            (shard_dir / f"part-{len(parts):02d}").write_bytes(payload)
            digest = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
            parts.append({"bytes": len(payload), "integrity": f"sha256-{digest}"})
    manifest = {
        "schema": 1,
        "version": version,
        "encoding": "gzip",
        "decodedBytes": size,
        "glue": f"engine/{version}/{glue.name}",
        "parts": parts,
    }
    (output / "engine-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(Path(__file__).with_name("_headers"), output / "_headers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="CMake-built site directory")
    parser.add_argument("output", type=Path, help="new Pages output directory")
    args = parser.parse_args()
    package(args.site, args.output)
