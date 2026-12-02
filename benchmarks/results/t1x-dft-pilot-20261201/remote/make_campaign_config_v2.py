"""Derive the formal-measurement config from a completed build and GPU4PySCF site."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


def check_build_paths(value, build: Path) -> None:
    """Reject stale build paths anywhere in the config, including path lists."""
    if isinstance(value, dict):
        for item in value.values():
            check_build_paths(item, build)
    elif isinstance(value, list):
        for item in value:
            check_build_paths(item, build)
    elif isinstance(value, str):
        for item in value.split(os.pathsep):
            path = Path(item)
            locations = (path, path.resolve()) if path.is_absolute() else (path,)
            for location in locations:
                for part in (location, *location.parents):
                    if re.fullmatch(r"build-[0-9a-fA-F]+", part.name) and part != build:
                        raise ValueError(f"path refers to another build: {item}")


def make_config(build: Path, site: Path) -> dict:
    if not site.is_dir():
        raise ValueError(f"missing GPU4PySCF site directory: {site}")
    config = json.loads((build / "campaign-config.json").read_text())
    contract = json.loads((build / "source.json").read_text())
    source = build / "source"
    library = build / "build/libgenerativeqc.so"
    gqc = config["arm_environment"]["gqc"]
    # CMake installs libgenerativeqc.so as a SONAME symlink chain
    # (.so -> .so.0 -> .so.0.1.0); require that chain to stay in the build directory.
    if (Path(config["source"]) != source or
            Path(gqc["GENERATIVEQC_LIBRARY"]) != library or
            not source.is_dir() or source.resolve() != source or
            not library.is_file() or library.resolve().parent != library.parent):
        raise ValueError(f"expected the source and native library under {build}")
    config["library_file"] = str(library.resolve())
    revision = contract["revision"]
    tag = re.fullmatch(r"build-([0-9a-fA-F]+)", build.name)
    if tag and not revision.startswith(tag[1]):
        raise ValueError(f"source revision {revision} does not match {build.name}")
    config["source_revision"] = revision
    config["native_source_identity"] = contract["native_source_identity"]
    digest = hashlib.sha256()
    with library.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    config["library_sha256"] = digest.hexdigest()

    # Keep the build-generated environment and replace the old reference site
    # in both search paths, as in make_g4p_config.py.
    gpu4pyscf = config["arm_environment"]["gpu4pyscf"]
    for key, prepend in (
        ("PYTHONPATH", [str(site)]),
        ("LD_LIBRARY_PATH", [
            str(site / subdir)
            for subdir in ("cutensor/lib", "gpu4pyscf/lib", "gpu4pyscf/lib/deps/lib")
            if (site / subdir).is_dir()
        ]),
    ):
        existing = gpu4pyscf.get(key, config["environment"].get(key, ""))
        kept = [path for path in existing.split(os.pathsep)
                if path and "/reference-site" not in path]
        gpu4pyscf[key] = os.pathsep.join(prepend + kept)

    # .../g4p-latest-20261202/site produces the original latest-20261202 label.
    site_name = site.parent.name if site.name == "site" else site.name
    config["gpu4pyscf_override"] = {"site": str(site), "label": site_name.removeprefix("g4p-")}
    check_build_paths(config, build)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, usage="%(prog)s BUILD_DIR G4P_SITE OUT"
    )
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("g4p_site", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        config = make_config(args.build_dir.resolve(), args.g4p_site.resolve())
        rendered = json.dumps(config, indent=1, allow_nan=False)
        with args.out.open("x") as stream:
            stream.write(rendered + "\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
