"""Check scientific compiler dependencies and report maintainability metrics."""

import argparse
import json
import sys
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from generativeqc_compiler.common.structure import (
    audit_external_compiler_public_api,
    audit_structure,
)


def main() -> typing.Any:
    """Exit unsuccessfully on an ownership violation; optionally print inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = audit_structure()
    external_api_errors = audit_external_compiler_public_api(
        (ROOT / "python", ROOT / "tools"), base_dir=ROOT
    )
    report["external_compiler_api_errors"] = external_api_errors
    all_errors = [*report["errors"], *external_api_errors]
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for error in all_errors:
            print(error, file=sys.stderr)
        print(
            f"Checked {len(report['modules'])} compiler modules; {len(all_errors)} dependency errors"
        )
    return bool(all_errors)


if __name__ == "__main__":
    raise SystemExit(main())
