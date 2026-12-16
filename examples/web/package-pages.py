"""Package a built workbench for Cloudflare Pages without rebuilding WASM."""

import argparse
import base64
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryFile

PART_BYTES = 16 * 1024 * 1024


def _package_variant(binary: Path, glue: Path, output: Path) -> dict:
    """Emit content-addressed gzip shards and paired JS glue under engine/<version>/."""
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
        shard_dir = output / "engine" / version
        shard_dir.mkdir(parents=True, exist_ok=True)
        (shard_dir / glue.name).write_bytes(glue_bytes)
        parts = []
        while payload := compressed.read(PART_BYTES):
            (shard_dir / f"part-{len(parts):02d}").write_bytes(payload)
            digest = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
            parts.append({"bytes": len(payload), "integrity": f"sha256-{digest}"})
    return {
        "schema": 1,
        "version": version,
        "encoding": "gzip",
        "decodedBytes": size,
        "glue": f"engine/{version}/{glue.name}",
        "parts": parts,
    }


def package(site: Path, output: Path, threaded_site: Path | None = None) -> None:
    """Write a fresh Pages directory with immutable, integrity-checked shards.

    Always packages the single-threaded fallback binary and optionally bundles a
    WebAssembly pthreads variant used automatically when crossOriginIsolated.
    """
    site, output = site.resolve(), output.resolve()
    if output.is_relative_to(site):
        raise ValueError("Pages output must be outside the input site")
    binary = site / "generativeqc_web.wasm"
    glue = site / "generativeqc_web.mjs"
    # A fresh directory avoids including obsolete versions or upload state.
    shutil.copytree(
        site,
        output,
        ignore=shutil.ignore_patterns(
            "generativeqc_web.wasm", "generativeqc_web_mt.wasm"
        ),
    )
    manifest = _package_variant(binary, glue, output)
    mt_root = threaded_site.resolve() if threaded_site else site
    mt_binary = mt_root / "generativeqc_web_mt.wasm"
    mt_glue = mt_root / "generativeqc_web_mt.mjs"
    if mt_binary.is_file() and mt_glue.is_file():
        manifest["threaded"] = _package_variant(mt_binary, mt_glue, output)
    elif threaded_site is not None:
        raise FileNotFoundError(f"Missing threaded WASM artifacts in {mt_root}")
    (output / "engine-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    css_path = output / "style.css"
    index_path = output / "index.html"
    if css_path.is_file() and index_path.is_file():
        # Bust browser/CDN caches automatically whenever style.css changes.
        css_hash = hashlib.sha256(css_path.read_bytes()).hexdigest()[:12]
        html = index_path.read_text(encoding="utf-8")
        updated = re.sub(
            r'href="style\.css(?:\?[^"]*)?"',
            f'href="style.css?v={css_hash}"',
            html,
            count=1,
        )
        index_path.write_text(updated, encoding="utf-8")
    sw_path = output / "sw.js"
    if sw_path.is_file():
        # Stamp sw.js with a content hash covering the packaged shell + manifest
        # so every new Pages deployment changes sw.js bytes and triggers PWA upgrade.
        sw_hasher = hashlib.sha256()
        stamped_files = [
            output / "index.html",
            output / "style.css",
            output / "manifest.webmanifest",
            output / "engine-manifest.json",
            *sorted(output.glob("*.mjs")),
        ]
        for file_path in stamped_files:
            if file_path.is_file():
                sw_hasher.update(file_path.name.encode("utf-8"))
                sw_hasher.update(b"\0")
                sw_hasher.update(file_path.read_bytes())
        sw_version = sw_hasher.hexdigest()[:12]
        sw_text = sw_path.read_text(encoding="utf-8")
        sw_updated = re.sub(
            r'const SW_BUILD_VERSION = "[^"]*";',
            f'const SW_BUILD_VERSION = "{sw_version}";',
            sw_text,
            count=1,
        )
        sw_path.write_text(sw_updated, encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("_headers"), output / "_headers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "site", type=Path, help="CMake-built single-threaded site directory"
    )
    parser.add_argument("output", type=Path, help="new Pages output directory")
    parser.add_argument(
        "--threaded-site",
        type=Path,
        default=None,
        help="optional CMake-built pthreads site directory (generativeqc_web_mt.*)",
    )
    args = parser.parse_args()
    package(args.site, args.output, args.threaded_site)
