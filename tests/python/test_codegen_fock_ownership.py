"""Ownership tests for compiler-generated Direct-Fock scatter math."""

from __future__ import annotations

import re
import subprocess
import sys
import typing
from pathlib import Path

import pytest
from generativeqc_compiler.integral import (
    FUSED_SHELL_SPEC_BY_NAME,
    KernelConsumer,
    build_fused_shell_plan,
    build_integral_ir,
    cuda_target_info,
    emit_shell_class_fused_cuda,
)
from generativeqc_compiler.integral.lowering.fock_accumulation import (
    emit_direct_fock_accumulation_header,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TEST_CUDA_TARGET = cuda_target_info("sm_120")


def test_direct_fock_scatter_cli_is_deterministic(tmp_path: Path) -> None:
    """Make the build-time compatibility header reproducible from checkout."""

    output = tmp_path / "generated_direct_fock_accumulation.cuh"
    command = [
        sys.executable,
        str(REPOSITORY_ROOT / "tools/generate_shell_kernels.py"),
        "--direct-fock-accumulation-output",
        str(output),
    ]
    subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)
    first = output.read_text(encoding="utf-8")
    subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)
    assert output.read_text(encoding="utf-8") == first
    assert first == emit_direct_fock_accumulation_header()


@pytest.mark.parametrize("name", ["ppps", "dpps", "dddd"])
def test_value_only_native_helpers_use_the_pruned_coulomb_table_stride(
    name: typing.Any,
) -> None:
    """A Fock-only manifest must index each emitted state through its IR table."""
    spec = FUSED_SHELL_SPEC_BY_NAME[name]
    integral = build_integral_ir(spec, consumers=(KernelConsumer.FOCK,))
    plan = build_fused_shell_plan(spec, integral=integral, target=TEST_CUDA_TARGET)
    source = emit_shell_class_fused_cuda(spec, plan)
    side = integral.maximum_coulomb_order + 1
    table = re.search(
        rf"generated_{spec.name}_coulomb_indices\[(\d+)\] = \{{(.*?)\}};",
        source,
        re.DOTALL,
    )
    assert table is not None
    values = [int(value) for value in re.findall(r"-?\d+", table.group(2))]
    assert int(table.group(1)) == len(values) == side**3
    assert f"(x_order * {side}U + y_order) * {side}U + z_order" in source
    # The common geometry helper still evaluates the derivative Boys order;
    # shrinking its scratch arrays with the lookup stride would overwrite it.
    geometry_side = spec.maximum_force_coulomb_order + 1
    assert f"double boys[{geometry_side}];" in source
    assert f"double coordinate_powers[3][{geometry_side}];" in source
    for index, (x, y, z) in enumerate(plan.coulomb_states):
        assert values[(x * side + y) * side + z] == index
