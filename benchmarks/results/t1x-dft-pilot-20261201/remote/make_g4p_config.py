"""Prepend a reference site to the GPU4PySCF arm of a campaign config."""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s BASE_CONFIG SITE_DIR OUT_CONFIG [LABEL]")
    parser.add_argument("base_config", type=Path)
    parser.add_argument("site_dir", type=Path)
    parser.add_argument("out_config", type=Path)
    parser.add_argument("label", nargs="?")
    args = parser.parse_args()
    site = args.site_dir.resolve()
    config = json.loads(args.base_config.read_text())
    arm = config["arm_environment"]["gpu4pyscf"]
    for key, paths in (
        ("PYTHONPATH", [str(site)]),
        ("LD_LIBRARY_PATH", [str(site / path) for path in
                            ("cutensor/lib", "gpu4pyscf/lib", "gpu4pyscf/lib/deps/lib") if (site / path).is_dir()]),
    ):
        if paths:
            existing = arm.get(key, config.get("environment", {}).get(key))
            if existing:
                # A fresh stack replaces the base config's reference site
                # entirely, so no package or library can come from the old one.
                paths += [p for p in existing.split(os.pathsep) if p and "/reference-site" not in p]
            arm[key] = os.pathsep.join(paths)
    config["gpu4pyscf_override"] = {"site": str(site)}
    if args.label is not None:
        config["gpu4pyscf_override"]["label"] = args.label
    with args.out_config.open("x") as stream:
        json.dump(config, stream, indent=1)
        stream.write("\n")
    print(arm["PYTHONPATH"].split(os.pathsep)[:2])


if __name__ == "__main__":
    main()
