"""Exercise shared compiler-cache ownership and recoverable master failures."""

import json
import os
import re
import subprocess
import textwrap
from pathlib import Path

import pytest
from test_ci_pr_cli_ccache import expression

ROOT = Path(__file__).resolve().parents[2]


def _job(name: str) -> str:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    section = workflow.split(f"\n  {name}:\n", 1)[1]
    return re.split(r"\n  [A-Za-z0-9_-]+:\n", section, maxsplit=1)[0]


def _step(job: str, name: str) -> str:
    return _job(job).split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]


def _compiler_restore(job: str) -> str:
    return next(
        step
        for step in re.split(r"\n      - ", _job(job))
        if "uses: actions/cache/restore@" in step and "path: ~/.cache/ccache" in step
    )


def _compiler_saves(job: str) -> list[str]:
    return [
        step
        for step in re.split(r"\n      - ", _job(job))
        if "uses: actions/cache/save@" in step and "path: ~/.cache/ccache" in step
    ]


def test_cpu_consumers_share_master_namespace_without_publishing() -> None:
    producer = _compiler_restore("master-cpu-cache")
    key = next(line.strip() for line in producer.splitlines() if "key:" in line)
    prefix = "ccache-linux-cpu-v4-ubuntu24-x86_64-"
    assert key.startswith(f"key: {prefix}")
    assert "restore-keys: |\n            " + prefix in producer
    header = _job("master-cpu-cache").split("\n    steps:\n", 1)[0]
    assert "github.event_name == 'push' && github.ref == 'refs/heads/master'" in header
    assert "'.github/scripts/ci_build_python_native.sh'" in key
    for job in ("cpu", "python-native", "cpu-benchmark"):
        restore = _compiler_restore(job)
        assert key in restore
        assert "restore-keys: |\n            " + prefix in restore
        assert "CCACHE_MAXSIZE: 2G" in _job(job).split("\n    steps:\n", 1)[0]
        assert not _compiler_saves(job)


def test_master_cpu_seed_executes_consumer_compiler_and_coverage_modes(
    tmp_path: Path,
) -> None:
    job = _job("master-cpu-cache")
    build_name = "Compile GCC, instrumented GCC, and Clang"
    prepare_name = "Prepare native CPU seed codegen"
    assert (
        job.index("      - name: Prepare Python 3.11 environment\n")
        < job.index(f"      - name: {prepare_name}\n")
        < job.index(f"      - name: {build_name}\n")
    )
    prepare = _step("master-cpu-cache", prepare_name)
    assert "uv pip install --python .venv/bin/python numpy" in prepare
    build = _step("master-cpu-cache", build_name)
    script = textwrap.dedent(build.split("        run: |\n", 1)[1])
    calls = tmp_path / "calls.jsonl"
    cmake = tmp_path / "cmake"
    cmake.write_text(
        "#!" + os.sys.executable + "\n"
        "import json, os, sys\n"
        "with open(os.environ['CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps([os.environ.get('CXX'), sys.argv[1:]]) + '\\n')\n"
    )
    cmake.chmod(0o755)
    cache = tmp_path / "ccache"
    cache.write_text("#!/bin/sh\nexit 0\n")
    cache.chmod(0o755)
    subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "CALLS": str(calls),
        },
        check=True,
        capture_output=True,
        text=True,
        cwd=tmp_path,  # The seed resets "build"; never delete the test runner's build.
        timeout=10,
    )
    records = [json.loads(line) for line in calls.read_text().splitlines()]
    configures = [(compiler, args) for compiler, args in records if "-S" in args]
    assert [compiler for compiler, _ in configures] == ["g++", "g++", "clang++"]
    assert len(records) == 6
    assert [args[args.index("-B") + 1] for _, args in configures] == [
        "build",
        "build",
        "build",
    ]
    builds = [args for _, args in records if "--build" in args]
    assert [args[args.index("--build") + 1] for args in builds] == [
        "build",
        "build",
        "build",
    ]
    for _, args in configures:
        assert "-DGENERATIVEQC_ENABLE_CUDA=OFF" in args
        assert "-DCMAKE_BUILD_TYPE=Release" in args
        assert f"-DPython3_EXECUTABLE={tmp_path / '.venv/bin/python'}" in args
        assert "-DGENERATIVEQC_COMPILER_CACHE=ccache" in args
    plain, coverage, clang = [args for _, args in configures]
    assert "-DCMAKE_CXX_FLAGS=" in plain and "-DCMAKE_CXX_FLAGS=" in clang
    flags = "-fprofile-arcs -ftest-coverage -fprofile-update=single"
    assert f"-DCMAKE_CXX_FLAGS={flags}" in coverage
    assert flags in _step("cpu", "Configure")
    assert "-DCMAKE_EXE_LINKER_FLAGS=--coverage" in coverage
    assert "-DCMAKE_SHARED_LINKER_FLAGS=--coverage" in coverage
    # Profile output directories are compiler identity. Never normalize them away.
    consumer_directory = re.search(r"-B (\S+)", _step("cpu", "Configure")).group(1)
    assert coverage[coverage.index("-B") + 1] == consumer_directory
    assert "ctest" not in _job("master-cpu-cache")


def test_master_seed_and_python_package_share_one_build_entry_point() -> None:
    """Seed the real package configuration instead of another CMake recipe."""
    seed = _step("master-cpu-cache", "Build Python native cache seed")
    producer = _step("python-native", "Build the CPU native library")
    entry = ".github/scripts/ci_build_python_native.sh"
    assert entry in seed and entry in producer
    assert entry not in _job("python")


def test_python_test_timeout_leaves_finite_setup_headroom() -> None:
    job = _job("python")
    tests = _step("python", "Run Python tests with coverage")
    # Evaluate the matrix rather than requiring identical expression shapes:
    # Every shard can miss optional probe caches; preserve its test allowance.
    pattern = r"^\s*timeout-minutes: (.+)$"
    job_limits = re.search(pattern, job.split("\n    steps:\n", 1)[0], re.MULTILINE)
    test_limits = re.search(pattern, tests, re.MULTILINE)
    assert job_limits and test_limits
    shards = re.search(r"shard: \[([^\]]+)\]", job)
    assert shards
    extended = {
        "core-a",
        "posthf-a",
        "posthf-b",
        "compiler-heavy-a",
        "compiler-heavy-b",
        "ecp-forces-a",
        "ecp-forces-b",
        "runtime-heavy",
    }
    for shard in (value.strip() for value in shards[1].split(",")):
        for event in (
            "pull_request",
            "push",
            "merge_group",
            "schedule",
            "workflow_dispatch",
        ):
            context = {"matrix.shard": shard, "github.event_name": event}
            full = event in {"schedule", "workflow_dispatch"}
            test_minutes = (
                90
                if full
                else 45
                if shard == "uccsd-forces"
                else 35
                if shard in extended
                else 30
            )
            assert expression(test_limits[1], context) == test_minutes
            job_minutes = expression(job_limits[1], context)
            assert job_minutes == (100 if full else 60)
            min_headroom = 10 if full else 15 if shard == "uccsd-forces" else 25
            assert job_minutes - test_minutes >= min_headroom
    assert "id: python_tests" in tests
    assert "continue-on-error:" not in tests
    assert "-m pytest" in tests and '"${collection_targets[@]}"' in tests


@pytest.mark.parametrize(
    ("job", "restore_id", "first_id", "last_id", "save_name", "complete_name"),
    [
        (
            "master-cpu-cache",
            "master_cpu_ccache",
            "cpu_seed",
            "python_seed",
            "Preserve partial master CPU compiler work",
            "Save complete CPU compiler cache",
        ),
        (
            "cuda-compile",
            "cuda_ccache",
            "cuda_prereq_build",
            "cuda_preflight",
            "Preserve partial master fast CUDA compiler work",
            "Save complete fast CUDA ccache on master",
        ),
        (
            "native-cli-artifact",
            "cli_ccache",
            "native_cli_build",
            "cli_smoke",
            "Preserve partial master CUDA compiler work",
            "Save complete shared CUDA ccache on master",
        ),
    ],
)
@pytest.mark.parametrize(
    ("event", "ref", "hit", "primary", "first", "last", "expected"),
    [
        ("push", "refs/heads/master", "false", "key", "success", "failure", True),
        ("push", "refs/heads/master", "", "key", "failure", "skipped", True),
        ("push", "refs/heads/master", "false", "key", "cancelled", "skipped", True),
        ("push", "refs/heads/master", "false", "key", "success", "cancelled", True),
        ("push", "refs/heads/master", "false", "key", "success", "success", False),
        ("push", "refs/heads/master", "true", "key", "success", "failure", False),
        ("push", "refs/heads/master", "false", "", "success", "failure", False),
        ("push", "refs/heads/master", "false", "key", "", "skipped", False),
        ("push", "refs/heads/master", "false", "key", "skipped", "skipped", False),
        (
            "pull_request",
            "refs/heads/master",
            "false",
            "key",
            "success",
            "failure",
            False,
        ),
        (
            "merge_group",
            "refs/heads/master",
            "false",
            "key",
            "success",
            "failure",
            False,
        ),
        (
            "workflow_dispatch",
            "refs/heads/master",
            "false",
            "key",
            "success",
            "failure",
            False,
        ),
        ("push", "refs/tags/v1.0.0", "false", "key", "success", "failure", False),
        ("push", "refs/heads/feature", "false", "key", "success", "failure", False),
    ],
)
def test_only_started_master_failures_preserve_distinct_recovery_keys(
    job: str,
    restore_id: str,
    first_id: str,
    last_id: str,
    save_name: str,
    complete_name: str,
    event: str,
    ref: str,
    hit: str,
    primary: str,
    first: str,
    last: str,
    expected: bool,
) -> None:
    save = _step(job, save_name)
    assert "always()" in save
    assert "timeout-minutes: 2" in save
    assert "continue-on-error: true" in save
    expression = save.split("        if: ", 1)[1].splitlines()[0].strip()
    expression = expression.removeprefix("${{").removesuffix("}}").strip()
    expression = expression.replace("always()", "true")
    values = {
        "github.event_name": event,
        "github.ref": ref,
        f"steps.{restore_id}.outputs.cache-primary-key": primary,
        f"steps.{restore_id}.outputs.cache-hit": hit,
        f"steps.{first_id}.outcome": first,
        f"steps.{last_id}.outcome": last,
    }
    for index, (source, _) in enumerate(values.items()):
        expression = expression.replace(source, f'"$VALUE_{index}"')
    result = subprocess.run(
        ["bash", "-c", f"if [[ {expression} ]]; then printf run; else printf skip; fi"],
        env={
            **os.environ,
            **{f"VALUE_{i}": value for i, value in enumerate(values.values())},
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.stdout == ("run" if expected else "skip")
    assert (
        "format('{0}-partial-{1}-{2}', "
        f"steps.{restore_id}.outputs.cache-primary-key, github.run_id, github.run_attempt)"
    ) in save
    complete = _step(job, complete_name)
    assert f"key: ${{{{ steps.{restore_id}.outputs.cache-primary-key }}}}" in complete
    assert "always()" not in complete and "failure()" not in complete
    assert "continue-on-error: true" in complete


def test_cuda_complete_snapshots_follow_each_disjoint_producer_and_validation() -> None:
    fast_job = _job("cuda-compile")
    fast_sequence = (
        "Compile production CUDA prerequisite archive",
        "Compile production CUDA and runtime CTest",
        "Check Fock and proposal preflight without a GPU",
        "Retire unused fast CUDA objects before publishing the cache",
        "Save complete fast CUDA ccache on master",
        "Publish trusted master fast CUDA ccache snapshot",
    )
    fast_positions = [fast_job.index("name: " + name) for name in fast_sequence]
    assert fast_positions == sorted(fast_positions)
    for name in fast_sequence[-2:]:
        step = _step("cuda-compile", name)
        assert (
            "github.event_name == 'push' && github.ref == 'refs/heads/master'" in step
        )
        assert "always()" not in step and "failure()" not in step

    cli_job = _job("native-cli-artifact")
    cli_sequence = (
        "Build monolithic C++ CUDA CLI (release or fast PR)",
        "Smoke-test release-mode native command",
        "Retire unused CUDA objects before publishing the cache",
        "Save complete shared CUDA ccache on master",
        "Decide whether master CLI CUDA snapshot needs refresh",
        "Publish trusted master CUDA ccache snapshot",
    )
    cli_positions = [cli_job.index("name: " + name) for name in cli_sequence]
    assert cli_positions == sorted(cli_positions)
    for name in (
        "Save complete shared CUDA ccache on master",
        "Publish trusted master CUDA ccache snapshot",
    ):
        step = _step("native-cli-artifact", name)
        assert (
            "github.event_name == 'push' && github.ref == 'refs/heads/master'" in step
        )
        assert "always()" not in step and "failure()" not in step

    fast_restore = _compiler_restore("cuda-compile")
    cli_restore = _compiler_restore("native-cli-artifact")
    assert "ccache-linux-cuda-fast-v1-12.9-sm120-" in fast_restore
    assert "ccache-linux-cuda-v4-12.9-sm120-" in fast_restore
    assert (
        "steps.cli_scope.outputs.tier == 'fast' && 'fast' || 'release'" in cli_restore
    )
    assert "ccache-linux-cuda-v4-12.9-sm120-" in cli_restore
    assert "steps.cli_snapshot_refresh.outputs.publish == 'true'" in cli_job
    assert "Seed fast CUDA CI objects in the shared cache" not in cli_job


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_codspeed_non_pr_events_initialize_all_setup_guards(event: str) -> None:
    header = _job("cpu-benchmark").split("\n    steps:\n", 1)[0]
    assert 'GENERATIVEQC_CODSPEED_RUN: "1"' in header
    selector = _step("cpu-benchmark", "Select change-aware PR CodSpeed coverage")
    assert "if: github.event_name == 'pull_request'" in selector
    assert event != "pull_request"
    for name in (
        "Install uv and Python 3.11",
        "Install ccache 4.14",
        "Restore shared Linux CPU ccache (CodSpeed)",
        "Reset CPU benchmark ccache statistics",
        "Build CPU benchmark library",
        "Show CPU benchmark ccache statistics",
        "Install benchmark dependencies",
    ):
        assert "if: env.GENERATIVEQC_CODSPEED_RUN != '0'" in _step(
            "cpu-benchmark", name
        )
    run = _step("cpu-benchmark", "Run CPU CodSpeed endpoint suite")
    assert "github.event_name != 'pull_request'" in run
    assert "steps.baseline.outputs.qualified == 'true'" in run


@pytest.mark.parametrize(
    ("changed", "expected_run"),
    [
        ("docs/index.md\n", "0"),
        ("tests/python/test_foo.py\n", "0"),
        ("manifests/maintenance/record.json\n", "0"),
        ("src/scf/rhf.cpp\n", "1"),
        ("src/cc/df_triples_cuda.cu\n", "1"),
        ("tools/generate_df_occupied_triples.py\n", "1"),
        ("CMakeLists.txt\n", "1"),
        (".github/workflows/ci.yml\n", "1"),
    ],
)
def test_pr_codspeed_selector_only_overrides_the_run_guard(
    tmp_path: Path, changed: str, expected_run: str
) -> None:
    selector = _step("cpu-benchmark", "Select change-aware PR CodSpeed coverage")
    script = selector.split("        run: |\n", 1)[1]
    script = "\n".join(line[10:] for line in script.splitlines())
    script = script.replace(
        "${{ github.event.pull_request.base.sha }}...${{ github.event.pull_request.head.sha }}",
        "base...head",
    )
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nprintf "%s" "$CHANGED_FILES"\n')
    git.chmod(0o755)
    output = tmp_path / "environment"
    subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GITHUB_ENV": str(output),
            "CHANGED_FILES": changed,
            "GENERATIVEQC_CODSPEED_RUN": "1",
            "GENERATIVEQC_CODSPEED_EXTRA_CASES": "wb97mv",
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    updates = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert updates == {"GENERATIVEQC_CODSPEED_RUN": expected_run}
    effective = {"GENERATIVEQC_CODSPEED_EXTRA_CASES": "wb97mv", **updates}
    assert effective["GENERATIVEQC_CODSPEED_EXTRA_CASES"] == "wb97mv"
