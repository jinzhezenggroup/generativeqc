"""Run the pinned upstream Array API suite without dtype or test exclusions."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _git(checkout: Path, *args: str) -> str:
    """Read source provenance without changing any checkout."""
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True, timeout=10
    ).strip()


def _verify_standard_inventory(suite: Path, api: str, module: str) -> int:
    """Compare the matrix to pinned core/extension stubs, excluding protocols."""
    stubs = suite / "array-api" / "src"
    suffix = "_" + api.replace(".", "_")
    prefix = f"array_api_stubs.{suffix}"
    sys.path[:0] = [str(ROOT / "python"), str(stubs)]
    expected = {
        name
        for path in (stubs / "array_api_stubs" / suffix).glob("*_functions.py")
        for name in import_module(f"{prefix}.{path.stem}").__all__
    }
    for extension in ("linalg", "fft"):
        expected.update(
            f"{extension}.{name}"
            for name in import_module(f"{prefix}.{extension}").__all__
        )
    actual = set(import_module(module).capabilities()["standard_operation_matrix"])
    if actual != expected:
        raise ValueError(
            "standard operation matrix disagrees with the pinned spec: "
            f"missing {sorted(expected - actual)}, extra {sorted(actual - expected)}"
        )
    return len(expected)


def _write_report(
    target: Path, raw: Path, contract: dict[str, object], inventoried: int
) -> None:
    """Bind pytest outcomes and upstream categories to the exact run inputs."""
    report = json.loads(raw.read_text())
    categories = defaultdict(Counter)
    for test in report["tests"]:
        module = test["nodeid"].split("::", 1)[0]
        categories[module][test["outcome"]] += 1
    target.write_text(
        json.dumps(
            {
                "schema": "generativeqc.array-api.eager-qualification.v1",
                "contract": contract,
                "standard_operations_inventoried": inventoried,
                "source_revision": _git(ROOT, "rev-parse", "HEAD"),
                "source_dirty": bool(
                    _git(
                        ROOT,
                        "status",
                        "--porcelain",
                        "--",
                        "python",
                        "manifests",
                        "tools",
                    )
                ),
                "python": platform.python_version(),
                "dependencies": {
                    name: version(name)
                    for name in ("numpy", "array-api-compat", "hypothesis", "pytest")
                },
                "exit_code": report["exitcode"],
                "summary": report["summary"],
                "outcomes_by_upstream_module": categories,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def main() -> int:
    """Verify suite/spec provenance and execute the complete CPU eager gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite", type=Path, help="checkout of data-apis/array-api-tests"
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="write a JSON receipt with outcomes per upstream module",
    )
    arguments = parser.parse_args()
    suite = arguments.suite.resolve()
    contract = json.loads((ROOT / "manifests/array_api_conformance.json").read_text())
    for checkout, expected in (
        (suite, contract["tests_revision"]),
        (suite / "array-api", contract["spec_revision"]),
    ):
        actual = _git(checkout, "rev-parse", "HEAD")
        if actual != expected:
            parser.error(f"{checkout}: expected revision {expected}, found {actual}")
        dirty = _git(checkout, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            parser.error(f"{checkout}: qualification requires an unmodified suite/spec")
    try:
        inventoried = _verify_standard_inventory(
            suite, contract["api_version"], contract["module"]
        )
    except ValueError as error:
        parser.error(str(error))
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("ARRAY_API_TESTS_")
    }
    environment.update(
        {
            "ARRAY_API_TESTS_MODULE": contract["module"],
            "ARRAY_API_TESTS_VERSION": contract["api_version"],
            "PYTHONPATH": os.pathsep.join((str(ROOT / "python"), str(suite))),
        }
    )
    # Do not inherit repository test selection, skip/xfail files or caller pytest
    # options: this gate must exercise every supported standard dtype and extension.
    environment.pop("PYTEST_ADDOPTS", None)
    command = [
        sys.executable,
        "-m",
        "pytest",
        str(suite / "array_api_tests"),
        "-q",
        "-rs",
        "--hypothesis-max-examples",
        str(contract["max_examples"]),
        "--hypothesis-disable-deadline",
        "--hypothesis-derandomize",
        "--skips-file",
        os.devnull,
        "--xfails-file",
        os.devnull,
    ]
    with tempfile.TemporaryDirectory(prefix="gqc-array-api-report-") as directory:
        raw = Path(directory) / "pytest.json"
        if arguments.report is not None:
            command.extend(("--json-report", "--json-report-file", str(raw)))
        result = subprocess.run(
            command, cwd=suite, env=environment, check=False, timeout=600
        )
        if arguments.report is not None:
            if not raw.is_file():
                parser.error("pytest did not emit a qualification report")
            _write_report(arguments.report, raw, contract, inventoried)
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
