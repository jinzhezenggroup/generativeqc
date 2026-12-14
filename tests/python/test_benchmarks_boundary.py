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
        "benchmarks/results/a100-shared-rys-xy-20261108/replay.py",
        "benchmarks/results/automatic-native-cuda-20261027/verify.py",
        "benchmarks/results/cbs-fast-diagnosis-20261021/verify.py",
        "benchmarks/results/cbs-fast-lambda-20261021/verify.py",
        "benchmarks/results/cbs-h100-5090-7109b3d2-20261106/replay.py",
        "benchmarks/results/cbs-independent-energy-20261023/replay.py",
        "benchmarks/results/cbs-independent-forces-20261024/replay.py",
        "benchmarks/results/cbs-independent-forces-20261024/verify.py",
        "benchmarks/results/cbs-routine-standard-20261025/verify.py",
        "benchmarks/results/ccsdt-external-forces-20261125/replay.py",
        "benchmarks/results/ccsdt-external-forces-conv-20261126/replay.py",
        "benchmarks/results/ccsdt-rese-20261125/replay.py",
        "benchmarks/results/cold-range-shared-source-20261106/replay.py",
        "benchmarks/results/cold-xc-ao-cache-20261107/replay.py",
        "benchmarks/results/combined-range-build-20261107/replay.py",
        "benchmarks/results/combined-range-source-20261107/replay.py",
        "benchmarks/results/cosx-contractions-1884/verify.py",
        "benchmarks/results/cosx-weighted-esp-1884/verify.py",
        "benchmarks/results/cpu-eri-coulomb-20261001/verify.py",
        "benchmarks/results/crbh20-cbs-20261125/replay.py",
        "benchmarks/results/df-charge-partitions-20261024/reproduce.py",
        "benchmarks/results/df-dft48-work-20261025/reproduce.py",
        "benchmarks/results/df-md-charge-splits-20261023/reproduce.py",
        "benchmarks/results/df-metric-pairs-20261025/reproduce.py",
        "benchmarks/results/df-raw-coulomb-20261023/reproduce.py",
        "benchmarks/results/df-response-capacity-20261025/reproduce.py",
        "benchmarks/results/dft-cold-stage1-20261023/reproduce.py",
        "benchmarks/results/dft-shared-rys-streaming-20261108/replay.py",
        "benchmarks/results/dft-streaming-master-20261109/replay.py",
        "benchmarks/results/direct-cold-resident-20261023/replay.py",
        "benchmarks/results/direct-complete-pair-20261106/replay.py",
        "benchmarks/results/direct-cooperative-md-20261105/replay.py",
        "benchmarks/results/direct-lr-weighted-20261106/replay.py",
        "benchmarks/results/direct-phase-moved-20261023/reproduce.py",
        "benchmarks/results/direct-range-default-20261105/replay.py",
        "benchmarks/results/direct-range-warm-anchor-20261105/replay.py",
        "benchmarks/results/disk-eri-20261025/reproduce.py",
        "benchmarks/results/exact-geometry-response-20261014/verify.py",
        "benchmarks/results/exact-integral-response-20261014/verify.py",
        "benchmarks/results/fast-source-floor-20261024/reproduce.py",
        "benchmarks/results/fast-source-screening-20261023/reproduce.py",
        "benchmarks/results/fitted-range-cold-20261024/reproduce.py",
        "benchmarks/results/full-df-aug-qz-3055-20261109/replay.py",
        "benchmarks/results/gfn2-current-source-20261114/replay.py",
        "benchmarks/results/gga-indexed-gemm-20261108/replay.py",
        "benchmarks/results/h100-cold-force-fixed30-20261105/replay.py",
        "benchmarks/results/h100-hf-shared-xy-opt-in-20261107/replay.py",
        "benchmarks/results/h100-shared-rys-xy-phase-a-20261106/replay.py",
        "benchmarks/results/h100-source-pair-20261030/replay.py",
        "benchmarks/results/h100-wb-lr-values-phase-a-20261106/replay.py",
        "benchmarks/results/hf-cold-defaults-20261107/replay.py",
        "benchmarks/results/hf-force-stationarity-20261109/replay.py",
        "benchmarks/results/hf-ordered-gram-20261025/reproduce.py",
        "benchmarks/results/hf48-control-isolation-20261108/replay.py",
        "benchmarks/results/host-full-eri-20261025/reproduce.py",
        "benchmarks/results/host-lr-eri-20261025/reproduce.py",
        "benchmarks/results/issue1598-incremental-direct-jk-20261011/verify.py",
        "benchmarks/results/issue3185-wb97mv-df-20261126/replay.py",
        "benchmarks/results/native-force-ao-20261117/replay.py",
        "benchmarks/results/native-grid-binding-20261024/reproduce.py",
        "benchmarks/results/occupied-xc-cold-20261023/reproduce.py",
        "benchmarks/results/occupied-xc-default-proposals-20261105/replay.py",
        "benchmarks/results/occupied-xc-families-20261105/replay.py",
        "benchmarks/results/occupied-xc-functionals-20261105/replay.py",
        "benchmarks/results/pbe0-composed-baseline-20261005/verify.py",
        "benchmarks/results/pbe0-cuda-schedule-20261006/verify.py",
        "benchmarks/results/pbe0-derivative-work-20261005/verify.py",
        "benchmarks/results/pbe0-force-followups-20261005/verify.py",
        "benchmarks/results/pbe0-incremental-refinement-20261007/verify.py",
        "benchmarks/results/pbe0-order5-pair-logs-20261005/verify.py",
        "benchmarks/results/pbe0-screened-pages-20261003/verify.py",
        "benchmarks/results/pbe0-weighted-order4-20261005/verify.py",
        "benchmarks/results/pbe0-weighted-order5-20261005/verify.py",
        "benchmarks/results/preao-force-integration-20261006/reproduce.py",
        "benchmarks/results/preliminary-scf-api/reproduce.py",
        "benchmarks/results/r2scan-density-gemm-20261107/replay.py",
        "benchmarks/results/r2scan-endpoints-20261025/reproduce.py",
        "benchmarks/results/r2scan3c-integrated-acceptance-20261016/verify.py",
        "benchmarks/results/r2scan3c-stationary-confirmation-20261016/verify.py",
        "benchmarks/results/range-separated-df-stable-20261015/verify.py",
        "benchmarks/results/readme-a100-20261108/replay.py",
        "benchmarks/results/readme-cbs-fast-20261020/verify.py",
        "benchmarks/results/readme-final-20261022/reproduce.py",
        "benchmarks/results/readme-final-20261024/reproduce.py",
        "benchmarks/results/readme-refresh-20261025/reproduce.py",
        "benchmarks/results/readme-refresh-20261026/reproduce.py",
        "benchmarks/results/rmd17-h100-steady-20261201/replay.py",
        "benchmarks/results/runtime-cache-state-20261023/reproduce.py",
        "benchmarks/results/scf-validation-gemm-20261024/reproduce.py",
        "benchmarks/results/shared-automatic-aot-20261027/verify.py",
        "benchmarks/results/shared-force-grid-20261106/replay.py",
        "benchmarks/results/shared-force-parameter-integration-20261028/verify.py",
        "benchmarks/results/vv10-history-cold-20261107/replay.py",
        "benchmarks/results/vv10-scf-features-20261106/replay.py",
        "benchmarks/results/wb-range-reuse-20261023/reproduce.py",
        "benchmarks/results/wb97mv-active-ao-20261003/verify.py",
        "benchmarks/results/wb97mv-cold-admission-20261004/verify.py",
        "benchmarks/results/wb97mv-stage-handoff-20261106/replay.py",
        "benchmarks/results/wb97mv-tzvpd-cold-20261004/verify.py",
        "benchmarks/results/xc-bounded-cross-20261024/reproduce.py",
        "benchmarks/results/xc-mapped-potential-1876/verify.py",
        "benchmarks/results/xc-spatial-bisection-20261023/reproduce.py",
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
