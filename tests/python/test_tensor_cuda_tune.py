"""Selection must reject noisy endpoints and incomplete resource information."""

from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc_compiler.common.cuda_resources import KernelResources, parse_resources
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.integral.tuning.resources import estimate_kernel_occupancy
from generativeqc_compiler.tensor.cuda_tune import (
    _compiled_cuda_cost,
    _static_compile_shortlist,
    endpoint_gate,
)


def test_endpoint_gate_accepts_clear_gain_and_rejects_noise_or_regression() -> None:
    assert endpoint_gate([10] * 8, [8] * 8)["passed"]
    assert not endpoint_gate([10] * 8, [9.95] * 8)["passed"]
    assert not endpoint_gate([10] * 8, [11] * 8)["passed"]
    assert not endpoint_gate([1, 100, 1, 100, 1, 100], [80, 1, 80, 1, 80, 1])["passed"]
    with pytest.raises(ValueError, match="positive and finite"):
        endpoint_gate([10] * 5, [np.nan] * 5)


def test_tensor_resources_include_zero_shared_memory_and_spills() -> None:
    diagnostics = """ptxas info    : Function properties for _Zkernel
    16 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 42 registers, 64 bytes lmem, used 0 barriers
ptxas info    : Function properties for _Zshared
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, used 1 barriers, 2048 bytes smem
"""
    a, b = parse_resources(diagnostics)
    assert (
        a.registers,
        a.stack_bytes,
        a.spill_store_bytes,
        a.spill_load_bytes,
        a.shared_bytes,
    ) == (42, 16, 8, 4, 0)
    assert a.local_bytes == 64
    assert b.shared_bytes == 2048
    assert b.local_bytes is None


def test_static_compile_shortlist_uses_target_aware_cuda_cost() -> None:
    target = cuda_target_info("sm_120")

    def proposal(regs: int, traffic: int, threads: int = 256) -> SimpleNamespace:
        return SimpleNamespace(
            status="ready",
            plan=SimpleNamespace(schedule=SimpleNamespace(threads=threads)),
            estimates={
                "profitability": {
                    "static": {
                        "semantic_traffic_bytes": traffic,
                        "estimated_registers_per_thread": regs,
                    }
                }
            },
        )

    # Candidate 0 has lower traffic but exceeds the 255 reg/thread hard limit
    # (zero resident blocks per SM). Candidate 1 fits with full residency.
    search = [proposal(300, 1000), proposal(32, 4000), proposal(64, 2000)]
    shortlist = _static_compile_shortlist(search, 2, target=target)
    indices = [idx for idx, _ in shortlist]
    assert 0 not in indices
    assert indices == [1, 2]


def test_compiled_cuda_cost_flags_spills_and_zero_residency() -> None:
    target = cuda_target_info("sm_120")
    spilling = {
        "static": {"semantic_traffic_bytes": 1024},
        "compiled": {
            "compiled_registers_per_thread": 64,
            "spill_store_bytes": 16,
            "spill_load_bytes": 8,
            "shared_bytes": 0,
        },
    }
    cost = _compiled_cuda_cost(spilling, target, 128)
    assert cost is not None
    assert cost.evidence_stage == "compiled"
    assert cost.spill_bytes == 24
    assert "compiled spill traffic is non-zero" in cost.diagnostics

    infeasible = {
        "static": {"semantic_traffic_bytes": 1024},
        "compiled": {
            "compiled_registers_per_thread": 260,
            "spill_store_bytes": 0,
            "spill_load_bytes": 0,
            "shared_bytes": 0,
        },
    }
    bad = _compiled_cuda_cost(infeasible, target, 128)
    assert bad is not None
    assert bad.resident_blocks_per_sm_upper_bound == 0
    assert "registers-per-thread" in bad.limiting_resources


def test_estimate_kernel_occupancy_delegates_to_static_cuda_cost_limits() -> None:
    target = cuda_target_info("sm_120")
    feasible = KernelResources(
        function="_Zok",
        registers=64,
        stack_bytes=0,
        spill_store_bytes=0,
        spill_load_bytes=0,
        shared_bytes=4096,
    )
    over_reg = KernelResources(
        function="_Zover",
        registers=300,
        stack_bytes=0,
        spill_store_bytes=16,
        spill_load_bytes=8,
        shared_bytes=0,
    )
    report = estimate_kernel_occupancy((feasible, over_reg), 128, target)
    assert report["available"] is True
    assert report["minimum_estimated_occupancy"] == 0.0
    kernels = {row["function"]: row for row in report["kernels"]}
    assert kernels["_Zok"]["resident_blocks_per_sm"] > 0
    assert kernels["_Zok"]["spill_bytes"] == 0
    assert kernels["_Zok"]["limiting_resources"]
    assert kernels["_Zover"]["resident_blocks_per_sm"] == 0
    assert kernels["_Zover"]["spill_bytes"] == 24
    assert "registers-per-thread" in kernels["_Zover"]["limiting_resources"]
