"""Exercise strict compiler caching for the CI-only native CUDA CLI build."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _step(name: str) -> str:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    job = workflow.split("\n  native-cli-artifact:\n", 1)[1]
    job = re.split(r"\n  [A-Za-z0-9_-]+:\n", job, maxsplit=1)[0]
    return job.split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]


def _fake_tools(tmp_path: Path, failure: str = "") -> dict[str, str]:
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    script = (
        "#!" + sys.executable + "\n"
        "import json, os, pathlib, sys\n"
        "tool = pathlib.Path(sys.argv[0]).name\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps([tool, args, "
        "os.environ.get('CCACHE_SLOPPINESS')]) + '\\n')\n"
        "if tool == 'cmake':\n"
        "    stage = 'build' if '--build' in args else 'configure'\n"
        "    if stage == 'build':\n"
        "        names = ['CCACHE_PREFIX', 'CCACHE_PREFIX_CPP', 'GENERATIVEQC_CI_COMPILE_TRACE_DIR']\n"
        "        pathlib.Path(os.environ['TRACE_CONFIG']).write_text(json.dumps({name: os.environ.get(name) for name in names}))\n"
        "    if stage == os.environ['FAIL_STAGE']:\n"
        "        sys.exit(23)\n"
        "elif '--show-stats' in args and '--verbose' in args:\n"
        "    print('Uncacheable calls: 2 / 3 (66.67%)')\n"
        "    print('  Could not use precompiled header: 2 / 2 (100.0%)')\n"
    )
    for name in ("cmake", "ccache"):
        executable = tmp_path / name
        executable.write_text(script)
        executable.chmod(0o755)
    return {
        **{
            key: value
            for key, value in os.environ.items()
            if key != "CCACHE_SLOPPINESS"
        },
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CALLS": str(tmp_path / "calls.jsonl"),
        "FAIL_STAGE": failure,
        "GITHUB_OUTPUT": str(tmp_path / "outputs.txt"),
        "TRACE_CONFIG": str(tmp_path / "trace_config.json"),
        "RUNNER_TEMP": str(tmp_path),
    }


@pytest.mark.parametrize("fast", ["ON", "OFF"])
@pytest.mark.parametrize("failure", ["", "configure", "build"])
@pytest.mark.parametrize("inherited_parallelism", ["", "8"])
def test_cli_ci_configures_non_pch_strict_caching_and_preserves_failures(
    tmp_path: Path, fast: str, failure: str, inherited_parallelism: str
) -> None:
    step = _step("Build monolithic C++ CUDA CLI (release or fast PR)")
    assert "continue-on-error:" not in step
    script = textwrap.dedent(step.split("        run: |\n", 1)[1])
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        cwd=tmp_path,
        env={
            **_fake_tools(tmp_path, failure),
            "CLI_FAST_COMPILE": fast,
            "CMAKE_BUILD_PARALLEL_LEVEL": inherited_parallelism,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == (23 if failure else 0), result.stdout + result.stderr
    records = [
        json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()
    ]
    assert records[0][:2] == ["ccache", ["--zero-stats"]]
    assert all(sloppiness is None for _, _, sloppiness in records)
    configures = [
        args for tool, args, _ in records if tool == "cmake" and "--build" not in args
    ]
    assert len(configures) == 1
    configure = configures[0]
    preset_name = configure[configure.index("--preset") + 1]
    presets = json.loads((ROOT / "CMakePresets.json").read_text())["configurePresets"]
    by_name = {preset["name"]: preset for preset in presets}

    def resolved_options(name: str) -> dict[str, str]:
        preset = by_name[name]
        parents = preset.get("inherits", ())
        if isinstance(parents, str):
            parents = (parents,)
        options: dict[str, str] = {}
        for parent in reversed(parents):
            options.update(resolved_options(parent))
        options.update(preset.get("cacheVariables", {}))
        return options

    # The normal preset keeps its optional cold-build PCH policy, including
    # inherited defaults. Only CI overrides it, for both compiler tiers.
    options = resolved_options(preset_name)
    assert options["GENERATIVEQC_ENABLE_CXX_PCH"] == "ON"
    options.update(arg[2:].split("=", 1) for arg in configure if arg.startswith("-D"))
    assert options["GENERATIVEQC_ENABLE_CXX_PCH"] == "OFF"
    assert options["GENERATIVEQC_COMPILER_CACHE"] == "ccache"
    assert options["GENERATIVEQC_CUDA_FAST_COMPILE"] == fast
    assert options["GENERATIVEQC_CUDA_COMPILE_JOBS"] == "2"
    assert options["GENERATIVEQC_AOT_COMPILE_JOBS"] == "2"
    builds = [
        args for tool, args, _ in records if tool == "cmake" and "--build" in args
    ]
    # An explicit build cap takes precedence over a larger inherited default,
    # while Ninja job pools keep heavy CUDA/AOT compiles bounded to 2 jobs.
    # Exercise the shell and real diagnostics wrapper, including failure status.
    assert builds == (
        []
        if failure == "configure"
        else [["--build", "--preset", preset_name, "--parallel", "4"]]
    )
    trace_config = tmp_path / "trace_config.json"
    if builds:
        assert json.loads(trace_config.read_text()) == {
            "CCACHE_PREFIX": str(tmp_path / "tools/ci_compile_trace.py"),
            "CCACHE_PREFIX_CPP": str(tmp_path / "tools/ci_compile_trace.py"),
            "GENERATIVEQC_CI_COMPILE_TRACE_DIR": str(tmp_path / "cli-compile-traces"),
        }
    else:
        assert not trace_config.exists()


def test_cli_verbose_statistics_include_uncacheable_reasons(tmp_path: Path) -> None:
    step = _step("Show detailed CLI compiler cache statistics")
    script = step.split("        run: ", 1)[1].strip()
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        cwd=tmp_path,
        env=_fake_tools(tmp_path),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert "Could not use precompiled header: 2 / 2" in result.stdout
    # Diagnostics must remain available after a failed build without converting
    # that failure into success or making a diagnostics failure a new gate.
    assert "continue-on-error: true" in step
    assert "always()" in step


@pytest.mark.parametrize("tier", ["skip", "fast", "release"])
@pytest.mark.parametrize("reset", ["", "false", "true"])
def test_cli_verbose_statistics_respect_skipped_builds(tier: str, reset: str) -> None:
    step = _step("Show detailed CLI compiler cache statistics")
    expression = step.split("        if: ", 1)[1].splitlines()[0]
    expression = expression.replace("always()", "true")
    expression = expression.replace("steps.cli_scope.outputs.tier", '"$TIER"')
    expression = expression.replace(
        "steps.native_cli_build.outputs.cache_stats_reset", '"$RESET"'
    )
    result = subprocess.run(
        ["bash", "-c", f"if [[ {expression} ]]; then printf run; else printf skip; fi"],
        env={**os.environ, "TIER": tier, "RESET": reset},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert result.stdout == ("run" if tier != "skip" and reset == "true" else "skip")
