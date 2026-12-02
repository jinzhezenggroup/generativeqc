"""Deterministic compilation boundaries for unchanged DF derivative mathematics."""

import json
import re
import subprocess
import sys
import typing
from pathlib import Path

import pytest
from generativeqc_compiler.integral import df_rys_shell
from generativeqc_compiler.integral.df_rys_shell import (
    RYS_SHELL_CLASSES,
    emit_df_rys_shell_cuda,
)
from generativeqc_compiler.integral.df_shell_derivatives import (
    AUXILIARY_G_SHELL_CLASSES,
    SHELL_CLASSES,
    SUPPORTED_SHELL_CLASSES,
    emit_df_shell_derivatives_cuda,
    select_shell_classes,
    shell_execution_variant,
    shell_schedule,
)
from generativeqc_compiler.integral.df_shell_units import emit_df_shell_units

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("angular", SUPPORTED_SHELL_CLASSES)
def test_execution_aliases_preserve_complete_schedules(
    angular: tuple[int, int, int],
) -> None:
    """All public choices retain ownership/storage; only equal choices share code."""
    representatives = [
        shell_execution_variant(angular, variant) for variant in range(3)
    ]
    for variant, representative in enumerate(representatives):
        assert representative in range(3)
        assert shell_schedule(angular, variant) == shell_schedule(
            angular, representative
        )
        assert shell_execution_variant(angular, representative) == representative
        for other in range(3):
            assert (representative == representatives[other]) == (
                shell_schedule(angular, variant) == shell_schedule(angular, other)
            )


@pytest.mark.parametrize("variant", [-1, 3, 4])
def test_execution_alias_rejects_unknown_schedule(variant: int) -> None:
    with pytest.raises(ValueError, match="schedule"):
        shell_execution_variant((0, 0, 0), variant)


@pytest.fixture(scope="module")
def units() -> typing.Any:
    return dict(emit_df_shell_units())


def specialization(source: typing.Any, declaration: typing.Any) -> typing.Any:
    """Extract one complete C++ struct, including nested method/loop bodies."""
    begin = source.index(declaration)
    brace = source.index("{", begin)
    depth = 0
    for index in range(brace, len(source)):
        depth += (source[index] == "{") - (source[index] == "}")
        if depth == 0:
            return source[begin : index + 2]
    raise AssertionError("unterminated emitted specialization")


@pytest.mark.ci_nightly
def test_units_cover_all_classes_once_and_are_deterministic(
    units: typing.Any,
) -> None:
    assert units == dict(emit_df_shell_units())
    canonical = [(a, b, c) for a, b, c in SUPPORTED_SHELL_CLASSES if a >= b]
    assert len(canonical) == 50
    assert len(units) == 3 + 4 * len(canonical)
    assert "generated_df_fp32_derivatives.cuh" in units
    assert "generated_df_fp32_auxiliary_g_derivatives.cuh" in units
    registry = units["generated_df_shell_dispatch.hpp"]
    calls = re.findall(r"operator\(\)<(\d),(\d),(\d)>\(df_shell_(\d{3})\)", registry)
    assert [tuple(map(int, row[:3])) for row in calls] == list(SUPPORTED_SHELL_CLASSES)
    assert all(f"{max(a, b)}{min(a, b)}{c}" == unit for a, b, c, unit in calls)
    for angular in canonical:
        name = "".join(map(str, angular))
        poly = units[f"df_shell_polynomial_{name}.cuh"]
        expected_fp32 = (
            "generated_df_fp32_auxiliary_g_derivatives.cuh"
            if angular[2] == 4
            else "generated_df_fp32_derivatives.cuh"
        )
        assert f'#include "{expected_fp32}"' in poly
        assert "generated_df_fp32_derivatives {" not in poly
        assert "generated_df_fp32_auxiliary_g_derivatives {" not in poly
        source = units[f"df_shell_{name}.cu"]
        assert f'GENERATIVEQC_DF_SHELL_MATH_HEADER "df_shell_math_{name}.cuh"' in source
        for kind in ("panel", "group", "packets"):
            assert f"launch_{kind}_class<{','.join(map(str, angular))}>" in source
        assert "production" not in source


def test_selected_class_math_and_schedules_are_byte_identical(
    units: typing.Any,
) -> None:
    polynomial = emit_df_shell_derivatives_cuda()
    rys = emit_df_rys_shell_cuda()
    for angular in SHELL_CLASSES:
        if angular[0] < angular[1]:
            continue
        name = "".join(map(str, angular))
        parameters = ",".join(map(str, angular))
        selected = units[f"df_shell_polynomial_{name}.cuh"]
        assert (
            "for_each_class" not in selected
        )  # No differing external template definitions.
        for variant in range(3):
            declaration = f"template<> struct Schedule<{parameters},{variant}>"
            assert specialization(selected, declaration) == specialization(
                polynomial, declaration
            )
        if max(angular) <= 1:
            declaration = f"template<> struct Shell<{parameters}>"
            assert specialization(selected, declaration) == specialization(
                polynomial, declaration
            )
        if angular in RYS_SHELL_CLASSES:
            declaration = f"template<> struct RysShell<{parameters}>"
            assert specialization(
                units[f"df_shell_math_{name}.cuh"], declaration
            ) == specialization(rys, declaration)
        policy = units[f"df_shell_policy_{name}.hpp"]
        mask = (
            1 << (15 * angular[0] + 5 * angular[1] + angular[2])
            if angular in RYS_SHELL_CLASSES
            else 0
        )
        assert f"rys_available_mask={mask}ULL" in policy
        assert (
            "inline constexpr" not in policy
        )  # Per-TU capabilities have internal linkage.
    # Auxiliary-g units carry their own Rys capability bit and specialization.
    for angular in AUXILIARY_G_SHELL_CLASSES:
        if angular[0] < angular[1]:
            continue
        name = "".join(map(str, angular))
        policy = units[f"df_shell_policy_{name}.hpp"]
        available = angular in RYS_SHELL_CLASSES
        mask = 1 << (15 * angular[0] + 5 * angular[1] + angular[2]) if available else 0
        assert f"rys_available_mask={mask}ULL" in policy
        parameters = ",".join(map(str, angular))
        declaration = f"template<> struct RysShell<{parameters}>"
        math = units[f"df_shell_math_{name}.cuh"]
        assert (declaration in math) == available
        if available:
            assert specialization(math, declaration) == specialization(
                emit_df_rys_shell_cuda(classes=(angular,)), declaration
            )


def test_class_local_math_change_does_not_invalidate_neighbors(
    units: typing.Any, monkeypatch: typing.Any
) -> None:
    original = df_rys_shell._emit_cooperative_shell

    def changed(angular: typing.Any, *, scalar_type: str = "double") -> typing.Any:
        lines = original(angular, scalar_type=scalar_type)
        return lines + (["// class-local edit"] if angular == (0, 0, 3) else [])

    monkeypatch.setattr(df_rys_shell, "_emit_cooperative_shell", changed)
    after = dict(emit_df_shell_units())
    assert {name for name in units if units[name] != after[name]} == {
        "df_shell_math_003.cuh"
    }


@pytest.mark.parametrize("classes", [[], [(4, 0, 0)], [(0, 0)], [(0, 0, 0)] * 2])
def test_invalid_subsets_are_rejected(classes: typing.Any) -> None:
    with pytest.raises(ValueError, match="supported orbital s/p/d/f"):
        select_shell_classes(classes)


def test_subset_order_is_canonical() -> None:
    assert select_shell_classes([(2, 1, 3), (0, 0, 0)]) == ((0, 0, 0), (2, 1, 3))


def test_policy_edit_preserves_numerical_source_bytes_and_mtimes(
    tmp_path: typing.Any,
) -> None:
    manifest = json.loads(
        (
            ROOT
            / "python/generativeqc_compiler/integral/production_df_derivatives.json"
        ).read_text()
    )
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(manifest))
    command = [
        sys.executable,
        str(ROOT / "tools/generate_df_kernels.py"),
        "--derivatives",
        "--output",
        str(tmp_path / "generated_df_derivatives.cuh"),
        "--shell-output",
        str(tmp_path / "generated_df_shell_derivatives.cuh"),
        "--shell-units-directory",
        str(tmp_path / "units"),
        "--df-production-manifest",
        str(policy),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=120)
    before = {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in (tmp_path / "units").iterdir()
    }
    original_policy = (tmp_path / "generated_df_production.hpp").read_bytes()
    manifest["architectures"]["sm_120"]["qualified"] = False
    policy.write_text(json.dumps(manifest))
    subprocess.run(command, check=True, capture_output=True, timeout=120)
    after = {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in (tmp_path / "units").iterdir()
    }
    assert before == after
    assert (tmp_path / "generated_df_production.hpp").read_bytes() != original_policy


def test_ci_cache_snapshots_version_compiler_and_build_inputs() -> None:
    for workflow in ("ci.yml", "wheels.yml"):
        source = (ROOT / ".github/workflows" / workflow).read_text()
        keys = [line for line in source.splitlines() if "key: ccache-" in line]
        assert keys
        for key in keys:
            if "key: ccache-python-probes-v2-" in key:
                # Probe transport fingerprints committed Git entries before
                # builds; real inventory-change tests cover both input trees.
                assert "${{ steps.python_probe_inputs.outputs.fingerprint }}" in key
                assert "run: python3 tools/ci_python_probe_key.py" in source
            else:
                assert "'cmake/**'" in key
                assert "'python/generativeqc_compiler/**'" in key
