"""Keep routine feedback bounded without truncating full qualification jobs."""

import re
from pathlib import Path

import pytest
from test_ci_pr_cli_ccache import expression
from test_ci_prose_workflow import assert_full_coverage_step

CPU_BUDGET_MINUTES = {"gcc": 50, "clang": 45}


def _assert_cpu_budget(workflow: str) -> None:
    section = workflow.split("\n  cpu:\n", 1)[1].split("\n  cuda-compile:\n", 1)[0]
    header = section.split("\n    steps:\n", 1)[0]
    match = re.search(r"^\s*timeout-minutes: (.+)$", header, re.MULTILINE)
    assert match, "CPU jobs need a finite cold-build and CTest budget"
    for compiler, expected in CPU_BUDGET_MINUTES.items():
        for ctest_shard in (1, 2, 3):
            for event in (
                "pull_request",
                "merge_group",
                "schedule",
                "workflow_dispatch",
            ):
                context = {
                    "matrix.compiler": compiler,
                    "matrix.ctest_shard": ctest_shard,
                    "github.event_name": event,
                }
                minutes = expression(match[1], context)
                assert type(minutes) is int
                assert minutes == expected
    assert (
        "compiler: ${{ github.event_name == 'pull_request' && "
        'fromJson(\'["gcc"]\') || fromJson(\'["gcc", "clang"]\') }}'
    ) in header
    assert "ctest_shard: [1, 2, 3]" in header
    assert "fail-fast: false" in header
    assert "continue-on-error:" not in header


def _assert_cpu_work_and_cache_lifecycle(workflow: str) -> None:
    section = workflow.split("\n  cpu:\n", 1)[1].split("\n  cuda-compile:\n", 1)[0]

    def step(name: str) -> str:
        return section.split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]

    assert "-DGENERATIVEQC_COMPILER_CACHE=ccache" in step("Configure")
    for name, command in (
        ("Build", "cmake --build build --parallel"),
        ("Test", "python3 .github/scripts/ci_run_ctest_shard.py --test-dir build"),
    ):
        block = step(name)
        assert command in block
        assert_full_coverage_step(block)
        assert "continue-on-error:" not in block
    assert section.index("      - name: Build\n") < section.index(
        "      - name: Test\n"
    )
    # PR/queue CPU correctness consumes a trusted snapshot; it no longer saves
    # per-matrix caches before CTest. Keep publication out of this consumer.
    assert "uses: actions/cache/save@" not in section
    restore = step("Restore shared Linux CPU ccache (CPU CTest)")
    assert "uses: actions/cache/restore@" in restore
    assert "path: ~/.cache/ccache" in restore

    seed = workflow.split("\n  master-cpu-cache:\n", 1)[1].split("\n  cpu:\n", 1)[0]
    header = seed.split("\n    steps:\n", 1)[0]
    assert (
        "if: github.event_name == 'push' && github.ref == 'refs/heads/master'" in header
    )
    assert "timeout-minutes: 55" in header
    # The complete producer saves independently of downstream correctness, so a
    # failing CTest/Python job cannot discard already successful compiler work.
    assert "needs:" not in header
    assert "continue-on-error:" not in header
    assert "ctest" not in seed and "lcov" not in seed

    def seed_step(name: str) -> str:
        return seed.split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]

    builds = (
        "Compile GCC, instrumented GCC, and Clang",
        "Build Python native cache seed",
    )
    complete_name = "Save complete CPU compiler cache"
    assert seed.index(f"      - name: {builds[0]}\n") < seed.index(
        f"      - name: {builds[1]}\n"
    )
    for name, command in zip(
        builds,
        ("cmake --build", "bash .github/scripts/ci_build_python_native.sh"),
        strict=True,
    ):
        block = seed_step(name)
        assert command in block
        assert "if:" not in block and "continue-on-error:" not in block
        assert seed.index(f"      - name: {name}\n") < seed.index(
            f"      - name: {complete_name}\n"
        )
    save = seed_step(complete_name)
    assert "uses: actions/cache/save@" in save
    assert "if: steps.master_cpu_ccache.outputs.cache-hit != 'true'" in save
    assert "key: ${{ steps.master_cpu_ccache.outputs.cache-primary-key }}" in save
    assert "always()" not in save and "failure()" not in save
    assert "continue-on-error: true" in save
    seed_restore = seed_step("Restore shared CPU ccache")
    key = next(line.strip() for line in seed_restore.splitlines() if "key:" in line)
    assert key in restore
    partial = seed_step("Preserve partial master CPU compiler work")
    assert "always()" in partial and "continue-on-error: true" in partial
    assert "timeout-minutes: 2" in partial
    assert (
        "format('{0}-partial-{1}-{2}', steps.master_cpu_ccache.outputs.cache-primary-key"
        in partial
    )
    ownership = step("Generate current CUDA ownership report")
    assert "if: matrix.compiler == 'gcc' && matrix.ctest_shard == 1" in ownership
    assert "python3 tools/report_cuda_ownership.py --check" in ownership
    assert "continue-on-error:" not in ownership
    coverage = step("Collect C++ coverage")
    assert (
        "if: matrix.compiler == 'gcc' && "
        "(github.event_name == 'schedule' || github.event_name == 'workflow_dispatch')"
        in coverage
    )
    assert (
        'lcov --capture --directory build --output-file "coverage-cpp-${{ matrix.ctest_shard }}.info"'
        in coverage
    )
    assert "continue-on-error:" not in coverage
    report = step("Preserve C++ coverage for the upload-only job")
    assert "name: coverage-report-cpp-${{ matrix.ctest_shard }}" in report
    assert "path: coverage-cpp-${{ matrix.ctest_shard }}.info" in report


def test_cpu_coverage_has_a_bounded_cold_build_budget() -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    _assert_cpu_budget(path.read_text())


@pytest.mark.parametrize("compiler", ["gcc", "clang"])
@pytest.mark.parametrize("ctest_shard", [1, 2, 3])
@pytest.mark.parametrize(
    "event", ["pull_request", "merge_group", "schedule", "workflow_dispatch"]
)
def test_cpu_budgets_preserve_instrumentation_and_bound_cold_builds(
    compiler: str, ctest_shard: int, event: str
) -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    section = (
        path.read_text().split("\n  cpu:\n", 1)[1].split("\n  cuda-compile:\n", 1)[0]
    )
    budget = re.search(r"^    timeout-minutes: (.+)$", section, re.MULTILINE)
    assert budget
    context = {
        "matrix.compiler": compiler,
        "matrix.ctest_shard": ctest_shard,
        "github.event_name": event,
    }
    instrumented = compiler == "gcc" and event in {"schedule", "workflow_dispatch"}
    assert expression(budget[1], context) == CPU_BUDGET_MINUTES[compiler]
    for flag, enabled in (
        (
            "COVERAGE_COMPILE_FLAGS",
            "-fprofile-arcs -ftest-coverage -fprofile-update=single",
        ),
        ("COVERAGE_LINK_FLAGS", "--coverage"),
    ):
        value = re.search(rf"^          {flag}: (.+)$", section, re.MULTILINE)
        assert value
        assert expression(value[1], context) == (enabled if instrumented else "")


def test_cpu_budget_preserves_required_work_and_independent_master_cache_save() -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    _assert_cpu_work_and_cache_lifecycle(path.read_text())


@pytest.mark.parametrize(
    ("budget", "valid"),
    [
        ("50", False),
        ("45", False),
        ("${{ matrix.compiler == 'gcc' && 50 || 45 }}", True),
        ("${{ matrix.compiler == 'clang' && 45 || 50 }}", True),
        (
            (
                "${{ matrix.compiler == 'gcc' && "
                "(github.event_name == 'schedule' || "
                "github.event_name == 'workflow_dispatch') && 50 || "
                "matrix.compiler == 'clang' && 45 || 50 }}"
            ),
            True,
        ),
        ("${{ matrix.compiler == 'clang' && 45 || 40 }}", False),
        ("${{ matrix.compiler == 'clang' && 45 || 15 }}", False),
        ("${{ matrix.compiler == 'clang' && 20 || 50 }}", False),
        ("${{ matrix.compiler == 'clang' && 35 || 50 }}", False),
        ("${{ matrix.compiler == 'clang' && 60 || 50 }}", False),
        (
            (
                "${{ matrix.compiler == 'gcc' && "
                "(github.event_name == 'schedule' || "
                "github.event_name == 'workflow_dispatch') && 20 || "
                "matrix.compiler == 'clang' && 45 || 50 }}"
            ),
            False,
        ),
        (
            (
                "${{ github.event_name == 'merge_group' && 15 || "
                "matrix.compiler == 'clang' && 45 || 50 }}"
            ),
            False,
        ),
    ],
)
def test_cpu_budget_contract_evaluates_policy_not_expression_spelling(
    budget: str, valid: bool
) -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    workflow = path.read_text()
    start = workflow.index("\n  cpu:\n")
    end = workflow.index("\n  cuda-compile:\n", start)
    cpu = re.sub(
        r"^    timeout-minutes: .+$",
        f"    timeout-minutes: {budget}",
        workflow[start:end],
        count=1,
        flags=re.MULTILINE,
    )
    candidate = workflow[:start] + cpu + workflow[end:]
    if valid:
        _assert_cpu_budget(candidate)
    else:
        with pytest.raises(AssertionError):
            _assert_cpu_budget(candidate)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "run: cmake --build build --parallel",
            "if: false\n        run: cmake --build build --parallel",
        ),
        (
            'python3 .github/scripts/ci_run_ctest_shard.py --test-dir build --shards 3 --shard "${{ matrix.ctest_shard }}" --parallel 2',
            'continue-on-error: true\n            python3 .github/scripts/ci_run_ctest_shard.py --test-dir build --shards 3 --shard "${{ matrix.ctest_shard }}" --parallel 2',
        ),
        ("uses: actions/cache/restore@", "uses: actions/cache/save@"),
        (
            "if: github.event_name == 'push' && github.ref == 'refs/heads/master'",
            "if: github.event_name == 'pull_request'",
        ),
        ("timeout-minutes: 55", "timeout-minutes: 55\n    needs: cpu"),
        (
            "if: steps.master_cpu_ccache.outputs.cache-hit != 'true'",
            "if: always() && steps.master_cpu_ccache.outputs.cache-hit != 'true'",
        ),
        (
            "format('{0}-partial-{1}-{2}', steps.master_cpu_ccache.outputs.cache-primary-key",
            "format('{0}', steps.master_cpu_ccache.outputs.cache-primary-key",
        ),
        (
            'lcov --capture --directory build --output-file "coverage-cpp-${{ matrix.ctest_shard }}.info"',
            "echo coverage-disabled",
        ),
    ],
)
def test_cpu_budget_and_cache_contract_rejects_regressions(
    before: str, after: str
) -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    workflow = path.read_text()
    assert before in workflow
    broken = workflow.replace(before, after)
    with pytest.raises(AssertionError):
        _assert_cpu_budget(broken)
        _assert_cpu_work_and_cache_lifecycle(broken)


def test_master_complete_cache_cannot_precede_the_python_seed() -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    workflow = path.read_text()
    start = workflow.index("      - name: Save complete CPU compiler cache\n")
    end = workflow.index(
        "      - name: Preserve partial master CPU compiler work\n", start
    )
    save = workflow[start:end]
    broken = workflow[:start] + workflow[end:]
    insertion = broken.index("      - name: Build Python native cache seed\n")
    broken = broken[:insertion] + save + broken[insertion:]
    with pytest.raises(AssertionError):
        _assert_cpu_work_and_cache_lifecycle(broken)


@pytest.mark.parametrize(
    "filename, job, shard, routine_minutes",
    [
        ("ci.yml", "python", "core-a", 60),
        ("ci.yml", "python", "core-b", 60),
        ("ci.yml", "python", "core-c", 60),
        ("ci.yml", "python", "core-d", 60),
        ("ci.yml", "python", "core-e", 60),
        ("ci.yml", "python", "core-f", 60),
        ("ci.yml", "python", "uccsd-forces", 60),
        ("ci.yml", "python", "runtime-heavy", 60),
        ("ci.yml", "python", "posthf-a", 60),
        ("ci.yml", "python", "posthf-b", 60),
        ("ci.yml", "python", "compiler-heavy-a", 60),
        ("ci.yml", "python", "compiler-heavy-b", 60),
        ("ci.yml", "python", "ecp-forces-a", 60),
        ("ci.yml", "python", "ecp-forces-b", 60),
        ("cumetal-cuda.yml", "cuda-tests", "", 75),
    ],
)
def test_full_qualification_has_a_separate_finite_budget(
    filename: str, job: str, shard: str, routine_minutes: int
) -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows" / filename
    section = path.read_text().split(f"\n  {job}:\n", 1)[1]
    header = section.split("\n    steps:\n", 1)[0]
    match = re.search(r"^\s*timeout-minutes: (.+)$", header, re.MULTILINE)
    assert match, "full qualification must have a finite timeout"
    budget = match[1]
    # Evaluate each matrix context without pinning equivalent expression spellings.
    context = {"matrix.shard": shard}
    for event in ("schedule", "workflow_dispatch"):
        full = expression(budget, {**context, "github.event_name": event})
        assert type(full) is int and 60 <= full <= 120
    for event in ("pull_request", "push"):
        assert (
            expression(budget, {**context, "github.event_name": event})
            == routine_minutes
        )
    # CuMetal PR/queue jobs can both require a cold native build before tests.
    queue_minutes = 75 if filename == "cumetal-cuda.yml" else routine_minutes
    assert (
        expression(budget, {**context, "github.event_name": "merge_group"})
        == queue_minutes
    )
    if filename == "ci.yml":
        assert "source .github/scripts/ci_select_python_shard.sh" in section
        selector = (
            path.parents[2] / ".github/scripts/ci_select_python_shard.sh"
        ).read_text(encoding="utf-8")
        assert '!= "schedule"' in selector and '!= "workflow_dispatch"' in selector


@pytest.mark.parametrize(
    "event", ("pull_request", "push", "merge_group", "schedule", "workflow_dispatch")
)
@pytest.mark.parametrize(
    ("shard", "job_minutes", "test_minutes"),
    (
        ("core-a", 60, 35),
        ("core-b", 60, 30),
        ("core-c", 60, 30),
        ("core-d", 60, 30),
        ("core-e", 60, 30),
        ("core-f", 60, 30),
        ("uccsd-forces", 60, 45),
        ("runtime-heavy", 60, 35),
        ("posthf-a", 60, 35),
        ("posthf-b", 60, 35),
        ("compiler-heavy-a", 60, 35),
        ("compiler-heavy-b", 60, 35),
        ("ecp-forces-a", 60, 35),
        ("ecp-forces-b", 60, 35),
    ),
)
def test_cold_python_setup_preserves_the_existing_test_deadline(
    event: str, shard: str, job_minutes: int, test_minutes: int
) -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    section = (
        path.read_text()
        .split("\n  python:\n", 1)[1]
        .split("\n  upload-coverage:\n", 1)[0]
    )
    test_step = section.split("      - name: Run Python tests with coverage\n", 1)[
        1
    ].split("\n      - ", 1)[0]
    job_limit = re.search(r"^    timeout-minutes: (.+)$", section, re.MULTILINE)
    test_limit = re.search(r"^        timeout-minutes: (.+)$", test_step, re.MULTILINE)
    assert job_limit and test_limit
    context = {"matrix.shard": shard, "github.event_name": event}
    full = event in {"schedule", "workflow_dispatch"}
    assert expression(test_limit[1], context) == (90 if full else test_minutes)
    assert expression(job_limit[1], context) == (100 if full else job_minutes)
    assert_full_coverage_step(test_step)
    assert "continue-on-error:" not in test_step


@pytest.mark.parametrize("outcome", ("success", "failure", "cancelled"))
@pytest.mark.parametrize("scope", ("full", "prose", "unknown"))
def test_python_diagnostics_survive_job_timeout_without_masking_tests(
    outcome: str, scope: str
) -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    section = (
        path.read_text()
        .split("\n  python:\n", 1)[1]
        .split("\n  upload-coverage:\n", 1)[0]
    )
    receipt = section.split(
        "      - name: Preserve transient benchmark/debug artifacts on failure\n",
        1,
    )[1].split("\n      - ", 1)[0]
    condition = re.search(r"^        if: (.+)$", receipt, re.MULTILINE)
    assert condition
    context = {
        "failure()": outcome == "failure",
        "cancelled()": outcome == "cancelled",
        "steps.prose_scope.outcome": "success" if scope != "unknown" else "failure",
        "steps.prose_scope.outputs.scope": scope,
    }
    assert expression(condition[1], context) == (
        outcome != "success" and scope != "prose"
    )
    assert "continue-on-error: true" in receipt
    assert "timeout-minutes: 2" in receipt
    assert ".artifacts/\n" in receipt
    assert "include-hidden-files: true" in receipt
    assert "retention-days: 14" in receipt


def test_python_ci_shards_the_known_long_tail_without_invalidating_ccache() -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    producer, consumers = (
        path.read_text().split("\n  python-native:\n", 1)[1].split("\n  python:\n", 1)
    )
    section = consumers.split("\n  cpu-benchmark:\n", 1)[0]
    # The large Bash selector is sourced to keep the CI step below 21K.
    # Combine both source files for the policy assertions below.
    section += (
        path.parents[2] / ".github/scripts/ci_select_python_shard.sh"
    ).read_text(encoding="utf-8")
    assert (
        "shard: [core-a, core-b, core-c, core-d, core-e, core-f, uccsd-forces, "
        "runtime-heavy, posthf-a, posthf-b, compiler-heavy-a, compiler-heavy-b, "
        "ecp-forces-a, ecp-forces-b]" in section
    )
    # Keep one dedicated bounded scientific tail shard in the same matrix job.
    assert "python-nightly:" not in section
    assert "env: &python_ci_env" not in section
    assert "steps: &python_ci_steps" not in section
    assert "source .github/scripts/ci_select_python_shard.sh" in section
    assert "test_targets+=(tests/python/test_wb97mv_complete.py)" in section
    assert 'test_targets+=("${nightly_hessian_paths[@]}")' in section
    assert "runtime-heavy)" in section
    assert "dist_mode=loadfile" in section
    assert "rebalance_paths=(" in section
    assert "rebalance_lookup" in section
    assert "pinned_core_owner" in section
    assert "current_index % 6" in section
    assert (
        "coverage-report-python-core-f"
        in path.read_text()
        .split("\n  upload-coverage:\n", 1)[1]
        .split("\n  pass:\n", 1)[0]
    )
    assert "name: python (${{ matrix.shard }})" in section
    assert "coverage-report-python-${{ matrix.shard }}" in section
    assert "benchmark-debug-${{ github.run_id }}-${{ matrix.shard }}" in section
    cache_line = next(
        line for line in producer.splitlines() if "key: ccache-linux-cpu-v4-" in line
    )
    assert "'tests/**'" not in cache_line
    assert "'tests/python/**'" not in cache_line
    assert 'GENERATIVEQC_ENABLE_CUDA: "OFF"' in producer
    assert 'cache-suffix: "python-cpu-v1"' in section
    assert "prune-cache: true" in section
    assert 'resolve_wheel_metadata(cuda=False)["dependencies"]' in section
    assert ".venv-gfn2-build" not in section
    for path_name in (
        "test_cc_complete_gradient.py",
        "test_ecp_heavy.py",
        "test_codegen_high_l.py",
        "test_codegen_production.py",
        "test_codegen_cuda_compile.py",
        "test_second_derivatives_inputs.py",
        "test_derivative_aot_audit.py",
        "test_eri_cpu_codegen.py",
        "test_rccsdt_native_codegen_dependencies.py",
        "test_df_cc_native_codegen.py",
        "test_ecp_public_cpu.py",
        "test_ecp_spd_cartesian_cpu.py",
        "test_ecp_spd_spherical_cpu.py",
        "test_response_native_rks.py",
        "test_response_native_uks.py",
        "test_mp2_public.py",
        "test_ccsd_t_orbital_response.py",
        "test_hessian_block.py",
        "test_grid_policy_convergence.py",
        "test_cc_triples_response_cuda.py",
        "test_codegen_schedules.py",
        "test_dft_batch.py",
        "test_ecp_multicenter.py",
        "test_cc_triples_lambda_response.py",
        "test_cc_lambda_response.py",
        "test_implicit_response.py",
        "test_df_rys.py",
        "test_hessian_numerical.py",
        "test_one_electron_cpu_codegen.py",
        "test_cc_solver.py",
        "test_cc_lambda_solver.py",
        "test_df_cc_native_solver.py",
        "test_df_lambda_matrix.py",
        "test_df_lambda_reduction.py",
        "test_xc_retirement.py",
        "test_stationary_cooperative_kernel_host.py",
        "test_hessian_reference.py",
        "test_hessian_hvp.py",
        "test_ecp_halogen_dft.py",
    ):
        assert path_name in section


def test_python_shard_run_step_stays_below_github_actions_size_limit() -> None:
    workflow = (
        Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    ).read_text(encoding="utf-8")
    section = workflow.split("      - name: Run Python tests with coverage\n", 1)[
        1
    ].split("      - name: Save native Python probes\n", 1)[0]
    raw_script = section.split("        run: |\n", 1)[1]
    script = "\n".join(
        line[10:] for line in raw_script.splitlines() if line.startswith("          ")
    )
    # GitHub rejects a run: command longer than 21,000 characters *before*
    # creating any jobs. Reserve at least 1,000 characters of headroom.
    assert len(script) < 20_000, len(script)
    assert "source .github/scripts/ci_select_python_shard.sh" in script


def test_python_ci_keeps_history_for_offline_retention_checks() -> None:
    # test_retention_20260925_objects.py recovers the actual trimmed inventories
    # from their recorded historical commit, with network and lazy fetch disabled.
    # A shallow or blob-filtered checkout cannot provide that mandatory gate.
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    section = (
        path.read_text()
        .split("\n  python:\n", 1)[1]
        .split("\n  upload-coverage:\n", 1)[0]
    )
    checkout = section.split("      - uses: actions/checkout@", 1)[1]
    checkout = checkout.split("\n      - ", 1)[0]
    assert re.search(r"^          fetch-depth: 0$", checkout, re.MULTILINE), (
        "Python CI needs complete Git history for test_retention_20260925_objects.py"
    )
    assert not re.search(r"^          filter:", checkout, re.MULTILINE), (
        "Offline retention must have the historical blobs before tests run"
    )


def test_f_shell_release_cache_tracks_only_its_compile_dependencies() -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    section = (
        path.read_text()
        .split("      - name: Restore f-shell release objects\n", 1)[1]
        .split("      - name: Compile five representative f classes", 1)[0]
    )
    key_line = next(
        line for line in section.splitlines() if "key: f-shell-cuda-" in line
    )
    assert "f-shell-cuda-v2-12.9-sm120-" in key_line
    for dependency in (
        "'python/generativeqc_compiler/common/**'",
        "'python/generativeqc_compiler/integral/**'",
        "'src/runtime/compensated_atomic.cuh'",
        "'src/runtime/compensated_output.hpp'",
        "'tools/validate_f_shells.py'",
        "'tools/generativeqc_validation/f_shell.py'",
    ):
        assert dependency in key_line
    for unrelated_scope in (
        "'include/**'",
        "'python/generativeqc_compiler/**'",
        "'tools/**'",
    ):
        assert unrelated_scope not in key_line
    assert "f-shell-cuda-v2-12.9-sm120-" in section
    assert "f-shell-cuda-12.9-sm120-" in section


def test_routine_python_ci_defers_qualification_scale_megatests() -> None:
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    section = (
        path.read_text()
        .split("\n  python:\n", 1)[1]
        .split("\n  upload-coverage:\n", 1)[0]
    )
    section += (
        path.parents[2] / ".github/scripts/ci_select_python_shard.sh"
    ).read_text(encoding="utf-8")
    for nodeid in (
        "tests/python/test_ccsd_t_complete_gradient.py::test_complete_ccsdt_gradient_matches_pinned_pyscf[nh3]",
        "tests/python/test_ecp_spd_cartesian_cpu.py::test_spd_force_analytic_and_reconverged_fd[pbe-rks]",
        "tests/python/test_ecp_spd_spherical_cpu.py::test_spd_force_analytic_and_reconverged_fd[pbe-rks]",
        "tests/python/test_ecp_spd_cartesian_cpu.py::test_spd_force_analytic_and_reconverged_fd[lda-uks]",
        "tests/python/test_ecp_spd_spherical_cpu.py::test_spd_force_analytic_and_reconverged_fd[lda-uks]",
    ):
        assert nodeid in section
