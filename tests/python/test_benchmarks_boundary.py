"""Architectural boundary guards preventing benchmarks/ bloat and reverse coupling."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Match direct paths (with or without a trailing slash) as well as component-
# joined paths such as `ROOT / "benchmarks" / "results"` or
# `Path("benchmarks", "results")`.
_BENCHMARKS_RESULTS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"benchmarks/results(?:/|[\"'\\,\s]|$)"),
    re.compile(r"""["']benchmarks["']\s*(?:/|,)\s*["']results["']"""),
)


def _references_benchmarks_results(text: str) -> bool:
    """Return whether source text references the benchmarks/results directory."""
    return any(
        pattern.search(text) is not None for pattern in _BENCHMARKS_RESULTS_PATTERNS
    )


# Runtime/CUDA/DF/density test suites that have been decoupled from
# benchmarks/results/ onto permanent fixtures under tests/reference_data/.
DECOUPLED_TESTS: tuple[str, ...] = (
    "tests/python/test_cross_functional_force_ao_cuda.py",
    "tests/python/test_density_workload_references.py",
    "tests/python/test_density_workload_storage.py",
    "tests/python/test_df_derivative_admission_cuda.py",
    "tests/python/test_df_derivative_auto_cuda.py",
    "tests/python/test_df_fast_candidate_cuda.py",
    "tests/python/test_df_force_active_ao_cuda.py",
    "tests/python/test_df_practical_response_cuda.py",
    "tests/python/test_df_retained_basis_fixtures.py",
    "tests/python/test_df_retained_occupied_response_cuda.py",
    "tests/python/test_df_shell_screening_cuda.py",
    "tests/python/test_df_single_final_exchange_cuda.py",
    "tests/python/test_df_warm_state_cuda.py",
    "tests/python/test_dft_df_auto_values_cuda.py",
    "tests/python/test_m06_2x_df_cuda.py",
    "tests/python/test_native_cross_functional_force_ao_cuda.py",
    "tests/python/test_r2scan3c_execution.py",
    "tests/python/test_range_separated_df.py",
)

# Shrinking legacy allowlist of one-off issue-named benchmark drivers.
# New benchmark entry points must live as maintained runners, never issueNNN_*.py.
LEGACY_ISSUE_DRIVERS: frozenset[str] = frozenset(
    {
        "benchmarks/issue1598_ks_cold_control.py",
        "benchmarks/issue174_precision_boundaries.py",
        "benchmarks/issue174_slice_e_matrix.py",
        "benchmarks/issue206_df_force_probe.py",
        "benchmarks/issue206_df_matrix.py",
        "benchmarks/issue206_rebuild.py",
        "benchmarks/issue206_resident_sentinel.py",
        "benchmarks/issue308_response_timeline.py",
        "benchmarks/issue308_stage_probe.py",
        "benchmarks/issue351_full_shell_cpu.py",
        "benchmarks/issue434_fixed_density.py",
        "benchmarks/issue437_practical_jkfit_work_ledger.py",
        "benchmarks/issue438_practical_operator_ledger.py",
        "benchmarks/issue469_cpu_simd.py",
        "benchmarks/issue992_pooled_direct_jk.py",
    }
)

# Shrinking legacy allowlist of per-campaign verifier scripts under
# benchmarks/results/. New evidence must use shared validators in tools/
# rather than checking in per-PR reproduce.py / verify.py / replay.py scripts.
LEGACY_CAMPAIGN_VERIFIERS: frozenset[str] = frozenset(
    {
        "benchmarks/results/cbs-fast-lambda-20261021/verify.py",
        "benchmarks/results/cold-range-shared-source-20261106/replay.py",
        "benchmarks/results/combined-range-build-20261107/replay.py",
        "benchmarks/results/combined-range-source-20261107/replay.py",
        "benchmarks/results/cosx-contractions-1884/verify.py",
        "benchmarks/results/fast-source-floor-20261024/reproduce.py",
        "benchmarks/results/hf-cold-defaults-20261107/replay.py",
        "benchmarks/results/issue1598-incremental-direct-jk-20261011/verify.py",
        "benchmarks/results/native-force-ao-20261117/replay.py",
        "benchmarks/results/occupied-xc-default-proposals-20261105/replay.py",
        "benchmarks/results/occupied-xc-families-20261105/replay.py",
        "benchmarks/results/pbe0-composed-baseline-20261005/verify.py",
        "benchmarks/results/readme-a100-20261108/replay.py",
        "benchmarks/results/vv10-scf-features-20261106/replay.py",
        "benchmarks/results/wb97mv-stage-handoff-20261106/replay.py",
    }
)


def test_src_never_references_benchmarks_results() -> None:
    """Production C++/CUDA sources must never depend on benchmarks/results/."""
    offenders: list[str] = []
    for path in sorted((ROOT / "src").rglob("*")):
        if not path.is_file():
            continue
        if _references_benchmarks_results(path.read_text(errors="ignore")):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, (
        f"src/ files must not reference benchmarks/results/: {offenders}"
    )


def test_decoupled_runtime_tests_do_not_reference_benchmarks_results() -> None:
    """Migrated runtime/CUDA/density tests must read from tests/reference_data/."""
    offenders: list[str] = []
    for rel in DECOUPLED_TESTS:
        path = ROOT / rel
        if path.is_file() and _references_benchmarks_results(
            path.read_text(errors="ignore")
        ):
            offenders.append(rel)
    assert not offenders, (
        "Decoupled tests must use tests/reference_data/, not benchmarks/results/: "
        f"{offenders}"
    )


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ('ROOT / "benchmarks/results/foo.json"', True),
        ('ROOT / "benchmarks/results" / "foo.json"', True),
        ('ROOT / "benchmarks" / "results" / "foo.json"', True),
        ('Path("benchmarks", "results", "foo.json")', True),
        ('ROOT / "tests/reference_data/df_basis_fixtures/cc-pvdz.json"', False),
    ],
)
def test_benchmarks_results_detector_handles_split_and_unslashed_paths(
    snippet: str, expected: bool
) -> None:
    """Verify the boundary detector catches slashless and component-joined paths."""
    assert _references_benchmarks_results(snippet) is expected


def test_no_new_issue_specific_benchmark_drivers() -> None:
    """Forbid adding new one-off benchmarks/issue*.py drivers (ratchet-down only)."""
    current = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "benchmarks").glob("issue*.py")
        if path.is_file()
    }
    unexpected = sorted(current - LEGACY_ISSUE_DRIVERS)
    assert not unexpected, (
        "Do not add new issue-specific drivers under benchmarks/; extend a "
        f"maintained runner documented in benchmarks/README.md: {unexpected}"
    )


def test_no_new_campaign_verifier_scripts_under_benchmarks_results() -> None:
    """Forbid adding new per-PR reproduce.py/verify.py/replay.py under benchmarks/results/."""
    forbidden_names = {"reproduce.py", "verify.py", "replay.py"}
    current = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "benchmarks/results").rglob("*.py")
        if path.is_file() and path.name in forbidden_names
    }
    unexpected = sorted(current - LEGACY_CAMPAIGN_VERIFIERS)
    assert not unexpected, (
        "Do not add new per-campaign verifier scripts under benchmarks/results/; "
        f"use shared validators under tools/: {unexpected}"
    )
