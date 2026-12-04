"""FP32 DF auxiliary warmup must finish with independent FP64 certificates."""

from __future__ import annotations

import os
import subprocess
import typing
from collections import Counter

import numpy as np
import pytest
from generativeqc_compiler.cc.df_hoist import build_df_auxiliary_reduction_programs
from generativeqc_compiler.cc.df_lambda_matrix import matrix_program
from generativeqc_compiler.cc.df_mixed_precision import (
    DF_CC_WARMUP_QUALIFICATION,
    auxiliary_warmup_program,
    resolve_warmup_precision_schedule,
)
from generativeqc_compiler.tensor import Program, describe_precision, execute
from generativeqc_compiler.tensor.native_dynamic import (
    arena_plan as _arena_plan,
)
from generativeqc_compiler.tensor.native_dynamic import (
    cross_size_arena_candidate,
    validate_dynamic_precision_schedule,
)
from generativeqc_compiler.tensor.native_dynamic import (
    emit_cpu_function as _cpu_function,
)
from generativeqc_compiler.tensor.native_dynamic import (
    emit_cuda_program as _cuda_program,
)
from generativeqc_compiler.tensor.native_dynamic import (
    emit_ordered_batch_accumulation as _ordered_batch_accumulation,
)
from test_df_cc_native_solver import _case, _run, _stream
from test_df_cc_native_solver import solver_probe as _solver_probe

from tools.generate_df_ccsd_hoisted import (
    batched_auxiliary_program,
    mixed_auxiliary_program,
)
from tools.generate_df_ccsd_hoisted import (
    cuda_header as hoisted_cuda_header,
)

solver_probe = _solver_probe

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("occupied,virtual,batch", [(1, 3, 1), (2, 3, 3), (3, 2, 2)])
def test_auxiliary_warmup_preserves_equations_and_bounded_rounding(
    occupied: int, virtual: int, batch: int
) -> None:
    _, _, arrays = _case(occupied, virtual, batch)
    pipeline = build_df_auxiliary_reduction_programs(occupied, virtual)
    values = {**arrays, **execute(pipeline.prepare, arrays).outputs}
    strict = matrix_program(pipeline.auxiliary, batch_size=batch)
    mixed = auxiliary_warmup_program(strict)
    actual = execute(
        mixed, {name: value.astype(np.float32) for name, value in values.items()}
    ).outputs
    expected = execute(strict, values).outputs
    assert mixed.provenance["fp64_source_equation"] == strict.logical_hash
    for name, reference in expected.items():
        assert actual[name].dtype == np.float32
        np.testing.assert_allclose(actual[name], reference, atol=2e-8, rtol=2e-5)
    assert Counter(node.op for node in mixed.nodes) == Counter(
        node.op for node in strict.nodes
    )
    schedule = describe_precision(mixed)
    assert {qualification for _, qualification in schedule.qualification_scope} == {
        DF_CC_WARMUP_QUALIFICATION
    }


@pytest.mark.parametrize("cross_size", [False, True])
def test_mixed_arena_halves_bytes_without_changing_slot_lifetimes(
    cross_size: bool,
) -> None:
    with cross_size_arena_candidate(cross_size):
        strict = _arena_plan(batched_auxiliary_program())
        mixed = _arena_plan(mixed_auxiliary_program())
    assert strict.slots == mixed.slots
    assert dict(strict.node_slots) == dict(mixed.node_slots)
    assert strict.identity != mixed.identity
    assert mixed.storage_dtype == "float32"


def test_native_mixed_emission_is_typed_and_pedantic() -> None:
    program = mixed_auxiliary_program()
    source = _cuda_program(
        program,
        "mixed_auxiliary",
        "MixedAuxiliaryOutputs",
        input_overrides={
            node.attrs["name"]: "s." + node.attrs["name"]
            for node in program.live_nodes
            if node.op == "input"
        },
        state_type="MixedAuxiliaryCudaState",
        arena_field="auxiliary_arena",
        batch_dim=True,
        output_fields=tuple(program.outputs),
        prepared_contractions="s.contractions",
    )
    assert "->float*" in source
    assert "runtime::PrecisionDtype::Fp32" in source
    assert "const double*" not in source
    assert "__dmul_rn" not in source


def test_hoisted_cuda_header_publishes_verified_precision_schedule_identities() -> None:
    """Generated DF-CCSD CUDA header must bind directly to PrecisionSchedule identity."""
    program = mixed_auxiliary_program()
    schedule = resolve_warmup_precision_schedule(
        program, expected_qualification=DF_CC_WARMUP_QUALIFICATION
    )
    header = hoisted_cuda_header()
    assert f'mixed_auxiliary_equation_hash="{program.logical_hash}"' in header
    assert (
        f'mixed_auxiliary_source_equation_hash="{batched_auxiliary_program().logical_hash}"'
        in header
    )
    assert (
        f'mixed_auxiliary_precision_schedule_identity="{schedule.identity}"' in header
    )
    assert (
        f'mixed_auxiliary_precision_request_identity="{schedule.request_identity}"'
        in header
    )
    assert (
        f'mixed_auxiliary_precision_qualification="{DF_CC_WARMUP_QUALIFICATION}"'
        in header
    )


def test_dynamic_emitters_reject_unqualified_or_tampered_fp32_programs() -> None:
    """Dynamic CUDA/CPU lowering and arena planning must fail closed on FP32 bypasses."""
    qualified = mixed_auxiliary_program()
    assert (
        validate_dynamic_precision_schedule(qualified).identity
        == describe_precision(qualified).identity
    )

    # Dynamic CPU lowering only supports uniform float64 storage.
    with pytest.raises(ValueError, match="uniform float64 storage"):
        _cpu_function(
            qualified,
            "illegal_fp32_cpu",
            "MixedAuxiliaryOutputs",
            batch_dim=True,
            output_fields=tuple(qualified.outputs),
        )

    # Stripping the tensor.precision request must fail closed everywhere.
    stripped = Program(
        qualified.outputs,
        provenance={
            "fp64_source_equation": qualified.provenance["fp64_source_equation"],
            "native_precision_boundary": DF_CC_WARMUP_QUALIFICATION,
        },
    )
    with pytest.raises(ValueError, match="request identity"):
        _arena_plan(stripped)
    with pytest.raises(ValueError, match="request identity"):
        _cuda_program(
            stripped,
            "unqualified",
            "MixedAuxiliaryOutputs",
            input_overrides={
                node.attrs["name"]: "s." + node.attrs["name"]
                for node in stripped.live_nodes
                if node.op == "input"
            },
            state_type="MixedAuxiliaryCudaState",
            arena_field="auxiliary_arena",
            batch_dim=True,
            output_fields=tuple(stripped.outputs),
        )
    with pytest.raises(ValueError, match="request identity"):
        _ordered_batch_accumulation(
            stripped,
            "unqualified",
            "MixedAuxiliaryCudaState",
            "MixedAuxiliaryOutputs",
            "s.q",
        )

    # Removing fp64_source_equation provenance on externally narrowed inputs must fail.
    no_source = Program(
        qualified.outputs,
        provenance={
            key: value
            for key, value in qualified.provenance.items()
            if key != "fp64_source_equation"
        },
    )
    with pytest.raises(ValueError, match="fp64_source_equation"):
        validate_dynamic_precision_schedule(no_source)

    # Mismatched native_precision_boundary label must fail closed.
    bad_boundary = Program(
        qualified.outputs,
        provenance={
            **qualified.provenance,
            "native_precision_boundary": "df-ccsd/unqualified-other-v1",
        },
    )
    with pytest.raises(ValueError, match="native_precision_boundary"):
        validate_dynamic_precision_schedule(bad_boundary)

    # Tampering with precision_request_identity must fail closed via describe_precision.
    tampered = Program(
        qualified.outputs,
        provenance={
            **qualified.provenance,
            "precision_request_identity": "0" * 64,
        },
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_dynamic_precision_schedule(tampered)

    # Expected qualification mismatch in resolve_warmup_precision_schedule fails closed.
    with pytest.raises(ValueError, match="expected DF warmup qualification"):
        resolve_warmup_precision_schedule(
            qualified, expected_qualification="df-lambda/fp32-auxiliary-warmup-v1"
        )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_CC_CUDA_TEST") != "1",
    reason="requires finite Slurm GPU allocation",
)
@pytest.mark.parametrize(
    "occupied,virtual,batch", [(2, 3, 5), (3, 7, 9), (3, 7, 14), (3, 10, 33)]
)
def test_native_warmup_has_strict_final_energy_amplitudes_and_residuals(
    solver_probe: tuple[Path, bool], occupied: int, virtual: int, batch: int
) -> None:
    if not solver_probe[1]:
        pytest.skip("the mixed auxiliary schedule is CUDA-only")
    _, _, arrays = _case(occupied, virtual, batch)
    strict, strict_one, strict_two = _run(solver_probe, arrays, occupied_pairs=False)
    mixed, mixed_one, mixed_two = _run(solver_probe, arrays, mixed_precision=True)
    assert strict["status"] == mixed["status"] == 0
    assert mixed["mixed_precision"] == 1 and mixed["mixed_precision_refused"] == 0
    assert mixed["mixed_evaluations"] > 0 and mixed["fp32_gemm_calls"] > 0
    assert mixed["precision_switches"] == 1
    assert mixed["strict_batch_size"] == max(1, min(batch, 8) // 2)
    assert max(mixed["r1"], mixed["r2"]) <= 1e-10
    np.testing.assert_allclose(mixed["energy"], strict["energy"], atol=2e-11, rtol=0)
    np.testing.assert_allclose(mixed_one, strict_one, atol=2e-10, rtol=0)
    np.testing.assert_allclose(mixed_two, strict_two, atol=2e-10, rtol=0)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_CC_CUDA_TEST") != "1",
    reason="requires finite Slurm GPU allocation",
)
def test_mixed_resource_refusal_keeps_strict_execution(
    solver_probe: tuple[Path, bool],
) -> None:
    if not solver_probe[1]:
        pytest.skip("CUDA-only candidate")
    _, _, arrays = _case(2, 3, 5)
    strict, one, two = _run(solver_probe, arrays, matrix=False)
    refused, actual_one, actual_two = _run(
        solver_probe, arrays, matrix=False, mixed_precision=True
    )
    assert strict["status"] == refused["status"] == 0
    assert refused["mixed_precision_refused"] == 1
    assert refused["mixed_evaluations"] == refused["fp32_gemm_calls"] == 0
    np.testing.assert_array_equal(actual_one, one)
    np.testing.assert_array_equal(actual_two, two)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_CC_CUDA_TEST") != "1",
    reason="requires finite Slurm GPU allocation",
)
@pytest.mark.parametrize("switch_residual", [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
def test_early_switch_preserves_independent_fp64_certificate(
    solver_probe: tuple[Path, bool], switch_residual: float
) -> None:
    """A loose warmup target is not permission to publish approximate amplitudes."""
    if not solver_probe[1]:
        pytest.skip("CUDA-only candidate")
    _, _, arrays = _case(3, 7, 14)
    strict, strict_one, strict_two = _run(solver_probe, arrays)
    mixed, actual_one, actual_two = _run(
        solver_probe,
        arrays,
        mixed_precision=True,
        mixed_switch_residual=switch_residual,
    )
    assert mixed["status"] == strict["status"] == 0
    assert mixed["mixed_precision"] == 1
    assert mixed["precision_switches"] == 1
    assert mixed["iterations_called"] > mixed["mixed_evaluations"]
    assert max(mixed["r1"], mixed["r2"]) <= 1e-10
    np.testing.assert_allclose(mixed["energy"], strict["energy"], atol=2e-11, rtol=0)
    np.testing.assert_allclose(actual_one, strict_one, atol=2e-10, rtol=0)
    np.testing.assert_allclose(actual_two, strict_two, atol=2e-10, rtol=0)


@pytest.mark.parametrize(
    "switch_residual", ["nan", "inf", "0", "-1e-5", "0.1", "1e-12"]
)
def test_requested_warmup_rejects_invalid_switch_target(
    solver_probe: tuple[Path, bool], switch_residual: str
) -> None:
    """Threshold tuning cannot bypass the finite separated-stage admission gate."""
    _, _, arrays = _case(2, 3, 5)
    process = subprocess.run(
        [str(solver_probe[0]), "--mixed-switch-residual", switch_residual],
        input=_stream(arrays, solver_probe[1], mixed_precision=True),
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert process.returncode != 0
    assert b"invalid RCCSD mixed-precision option" in process.stderr
    assert not process.stdout


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_CC_CUDA_TEST") != "1",
    reason="requires finite Slurm GPU allocation",
)
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("occupied,occupied_pairs", [(1, False), (3, False), (3, True)])
def test_strict_pair_boundary_preserves_supplied_state_contract(
    solver_probe: tuple[Path, bool],
    symmetric: bool,
    occupied: int,
    occupied_pairs: bool,
) -> None:
    """Physical symmetry is independent of optional spectator-pair contractions.

    Even the one-occupied/dense schedules need the mixed handoff projection;
    supplied asymmetric guesses must remain outside that projection contract.
    """
    if not solver_probe[1]:
        pytest.skip("CUDA-only candidate")
    _, _, arrays = _case(occupied, 7, 14)
    if not symmetric:
        arrays["t2"][0, occupied - 1, 0, 1] = np.nextafter(
            arrays["t2"][0, occupied - 1, 0, 1], 1.0
        )
    strict, one, two = _run(
        solver_probe, arrays, packed_diis=True, occupied_pairs=False
    )
    mixed, actual_one, actual_two = _run(
        solver_probe,
        arrays,
        packed_diis=True,
        mixed_precision=True,
        occupied_pairs=occupied_pairs,
    )
    assert strict["status"] == mixed["status"] == 0
    assert mixed["mixed_pair_projection_calls"] == int(symmetric)
    if symmetric:
        if occupied_pairs:
            assert mixed["packed_diis"] == 1
            assert mixed["pair_evaluations"] > 0
        assert mixed["mixed_pair_projection_bytes"] == 2 * arrays["t2"].nbytes
    else:
        assert mixed["pair_initial_symmetry_refused"] == int(occupied_pairs)
    np.testing.assert_allclose(mixed["energy"], strict["energy"], atol=2e-11, rtol=0)
    np.testing.assert_allclose(actual_one, one, atol=2e-10, rtol=0)
    np.testing.assert_allclose(actual_two, two, atol=2e-10, rtol=0)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_CC_CUDA_TEST") != "1",
    reason="requires finite Slurm GPU allocation",
)
def test_warmup_limit_discards_the_carried_mixed_trial(
    solver_probe: tuple[Path, bool],
) -> None:
    """Exhaustion in a trial must reevaluate its accepted state in FP64."""
    if not solver_probe[1]:
        pytest.skip("CUDA-only candidate")
    _, _, arrays = _case(3, 7, 14)
    strict, one, two = _run(solver_probe, arrays)
    mixed, actual_one, actual_two = _run(
        solver_probe,
        arrays,
        mixed_precision=True,
        mixed_two_evaluation_limit=True,
    )
    assert mixed["status"] == strict["status"] == 0
    assert mixed["mixed_evaluations"] == 2
    assert mixed["precision_switches"] == 1
    assert max(mixed["r1"], mixed["r2"]) <= 1e-10
    np.testing.assert_allclose(mixed["energy"], strict["energy"], atol=2e-11, rtol=0)
    np.testing.assert_allclose(actual_one, one, atol=2e-10, rtol=0)
    np.testing.assert_allclose(actual_two, two, atol=2e-10, rtol=0)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_CC_CUDA_TEST") != "1",
    reason="requires finite Slurm GPU allocation",
)
def test_fp32_overflow_cannot_publish_a_strict_result(
    solver_probe: tuple[Path, bool],
) -> None:
    if not solver_probe[1]:
        pytest.skip("CUDA-only candidate")
    _, _, arrays = _case(2, 3, 5)
    arrays["bvv"].fill(1e40)
    process = subprocess.run(
        [str(solver_probe[0])],
        input=_stream(arrays, True, mixed_precision=True),
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert process.returncode != 0
    assert b"nonfinite RCCSD generated CUDA tensor" in process.stderr
    assert not process.stdout
