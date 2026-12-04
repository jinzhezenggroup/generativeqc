"""Guards for the issue-356 Direct-HF retirement classification."""

import copy
import json
from pathlib import Path

import pytest
from generativeqc_compiler.integral.lowering.fock_accumulation import (
    emit_direct_fock_accumulation_header,
)
from generativeqc_compiler.integral.weighted_eri_cuda import (
    emit_low_order_weighted_header,
    emit_order4_weighted_header,
    emit_order5_weighted_header,
)

from tools.check_direct_hf_retirement import (
    DEFAULT_LEDGER,
    validate_retirement_ledger,
)
from tools.report_cuda_ownership import load_ledger

ROOT = Path(__file__).resolve().parents[2]


def _inputs() -> tuple[dict, dict]:
    return (
        json.loads(DEFAULT_LEDGER.read_text()),
        load_ledger(ROOT / "manifests/cuda_ownership"),
    )


def test_direct_hf_retirement_ledger_covers_every_scientific_direct_file_once() -> None:
    retirement, ownership = _inputs()
    summary = validate_retirement_ledger(ROOT, retirement, ownership)
    assert summary["issue"] == 356
    assert summary["scientific_files"] > 0
    assert summary["statuses"]["performance-exception"] > 0
    assert summary["statuses"]["unsupported-fallback"] > 0
    assert summary["statuses"]["scientific-policy"] > 0


def test_new_scientific_direct_file_must_be_classified() -> None:
    retirement, ownership = _inputs()
    ownership = copy.deepcopy(ownership)
    ownership["files"].append(
        {
            "path": "src/scf/cuda/direct_unclassified.cuh",
            "role": "scientific",
            "subsystem": "direct_integrals",
            "reason": "test-only unclassified science",
            "regions": [],
        }
    )
    with pytest.raises(ValueError, match="unclassified=.*direct_unclassified"):
        validate_retirement_ledger(ROOT, retirement, ownership)


def test_duplicate_retirement_family_ownership_is_rejected() -> None:
    retirement, ownership = _inputs()
    retirement = copy.deepcopy(retirement)
    duplicate = retirement["families"][0]["files"][0]
    retirement["families"][1]["files"].append(duplicate)
    with pytest.raises(ValueError, match="appears in both"):
        validate_retirement_ledger(ROOT, retirement, ownership)


def test_runtime_only_file_cannot_be_counted_as_retirement_science() -> None:
    retirement, ownership = _inputs()
    retirement = copy.deepcopy(retirement)
    runtime_path = next(
        row["path"]
        for row in ownership["files"]
        if row["path"].startswith("src/scf/cuda/direct_") and row["role"] == "runtime"
    )
    retirement["families"][0]["files"].append(runtime_path)
    with pytest.raises(ValueError, match="runtime-only"):
        validate_retirement_ledger(ROOT, retirement, ownership)


def test_scientific_family_cannot_claim_independent_oracle_status() -> None:
    retirement, ownership = _inputs()
    retirement = copy.deepcopy(retirement)
    retirement["families"][0]["status"] = "oracle"
    with pytest.raises(ValueError, match="oracle.*semantic"):
        validate_retirement_ledger(ROOT, retirement, ownership)


@pytest.mark.parametrize(
    "name",
    [
        "direct_force_low_order.cuh",
        "direct_force_low_order_sources.cuh",
        "direct_force_order2.cuh",
        "direct_force_order3.cuh",
        "direct_force_order4_sources.cuh",
        "direct_force_order5_sources.cuh",
        "direct_force_quartet.cuh",
    ],
)
def test_low_order_force_adapters_are_runtime_only(name: str) -> None:
    """Retired low-order Direct-force adapters are thin runtime task wrappers."""
    retirement, ownership = _inputs()
    assert not (ROOT / "src/scf/cuda/direct_native_psss.cuh").exists()
    assert not (ROOT / "src/scf/cuda/direct_force_scatter.cuh").exists()
    path = f"src/scf/cuda/{name}"
    roles = {row["path"]: row["role"] for row in ownership["files"]}
    assert roles[path] == "runtime"
    assert all(
        family["id"] != "native-low-order-force" for family in retirement["families"]
    )
    assert all(path not in family["files"] for family in retirement["families"])


@pytest.mark.parametrize(
    "name",
    [
        "direct_force_low_order.cuh",
        "direct_force_low_order_sources.cuh",
        "direct_force_order2.cuh",
        "direct_force_order3.cuh",
    ],
)
def test_low_order_cached_geometry_and_contraction_are_compiler_owned(
    name: str,
) -> None:
    """Keep cached Gaussian geometry and primitive-pair contraction compiler-owned."""
    source = (ROOT / "src/scf/cuda" / name).read_text(encoding="utf-8")
    assert "generated_weighted_eri::contract_weighted_primitive_pairs" in source
    assert "geometry.rho = p * q / (p + q)" not in source
    assert "2.0 * pow(kPi, 2.5)" not in source
    assert "geometry.decay[0][axis] =" not in source


def test_direct_cached_geometry_and_source_roots_are_generated_from_shared_ir() -> None:
    """Keep Direct cached-pair geometry, primitive contraction, and root tables compiler-owned."""
    low_order = emit_low_order_weighted_header(inline_single_use=True)
    assert "make_direct_cached_geometry" in low_order
    assert "canonical_component_index" in low_order
    assert "contract_weighted_primitive_pairs" in low_order
    assert "struct LowOrderSourceRoots" in low_order
    assert "first_pair.reduced_exponent" in low_order
    assert "second_pair.reduced_exponent" in low_order
    assert "first_pair.weighted_coefficient" in low_order
    assert "second_pair.weighted_coefficient" in low_order
    assert "return boys_argument;" in low_order
    for name in (
        "ssss",
        "psss",
        "psps",
        "ppss",
        "dsss",
        "ppps",
        "dsps",
        "dpss",
        "fsss",
    ):
        assert f"IndependentGradient {name}_force(" in low_order

    order4 = emit_order4_weighted_header()
    assert "struct Order4SourceRoots" in order4
    order5 = emit_order5_weighted_header()
    assert "struct Order5SourceRoots" in order5


@pytest.mark.parametrize(
    "name",
    [
        "direct_force_low_order.cuh",
        "direct_force_low_order_sources.cuh",
        "direct_force_order2.cuh",
        "direct_force_order3.cuh",
        "direct_force_quartet.cuh",
    ],
)
def test_direct_force_unique_center_collection_is_compiler_owned(name: str) -> None:
    """Keep unique-center collection in the compiler-generated Fock/force scatter header."""
    source = (ROOT / "src/scf/cuda" / name).read_text(encoding="utf-8")
    assert '#include "scf/cuda/direct_force_scatter.cuh"' not in source
    assert "direct_force_unique_center_atoms" in source
    assert "duplicate_center" not in source


@pytest.mark.parametrize(
    "name",
    [
        "direct_force_low_order.cuh",
        "direct_force_low_order_sources.cuh",
        "direct_force_order2.cuh",
        "direct_force_order3.cuh",
    ],
)
def test_low_order_force_recovery_and_scatter_are_compiler_owned(name: str) -> None:
    """Keep translational recovery and atom scatter in compiler-generated code."""
    source = (ROOT / "src/scf/cuda" / name).read_text(encoding="utf-8")
    assert "scatter_direct_force_independent_gradient" in source
    assert "double derivative_sum[3]{};" not in source
    assert "fourth_derivative" not in source

    generated = emit_direct_fock_accumulation_header()
    assert "direct_force_unique_center_atoms(" in generated
    assert "scatter_direct_force_independent_gradient(" in generated
    assert "recover_direct_force_cartesian_gradient(" in generated
    assert "accumulate_direct_force_unique_center_gradient(" in generated
    assert "scatter_direct_force_unique_center_step(" in generated
    assert "scatter_direct_force_recovered_center(" in generated
    assert "fourth_derivative -= value" in generated
    assert (
        "atomicAdd(forces + final_coordinate + axis, derivative_sum[axis])" in generated
    )


def test_generated_low_order_force_roots_remain_in_use() -> None:
    """Preserve generated force roots across all low-order runtime adapters."""
    assert not (ROOT / "src/scf/cuda/direct_native_pair_order2_gradient.cuh").exists()
    low_order = (ROOT / "src/scf/cuda/direct_force_low_order.cuh").read_text(
        encoding="utf-8"
    )
    assert "generated_weighted_eri::LowOrderSourceRoots<kSsssShellClass>" in low_order
    assert "generated_weighted_eri::LowOrderSourceRoots<kPsssShellClass>" in low_order

    order2 = (ROOT / "src/scf/cuda/direct_force_order2.cuh").read_text(encoding="utf-8")
    assert "generated_weighted_eri::LowOrderSourceRoots<TargetShellClass>" in order2

    order3 = (ROOT / "src/scf/cuda/direct_force_order3.cuh").read_text(encoding="utf-8")
    assert "generated_weighted_eri::LowOrderSourceRoots<TargetShellClass>" in order3

    order4 = (ROOT / "src/scf/cuda/direct_force_order4_sources.cuh").read_text(
        encoding="utf-8"
    )
    assert "using generated_weighted_eri::Order4SourceRoots;" in order4

    order5 = (ROOT / "src/scf/cuda/direct_force_order5_sources.cuh").read_text(
        encoding="utf-8"
    )
    assert "using generated_weighted_eri::Order5SourceRoots;" in order5
