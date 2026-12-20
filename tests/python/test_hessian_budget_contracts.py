"""Regression tests for Calculator second-order budget defaults and public capabilities (#3776)."""

from __future__ import annotations

import inspect

import generativeqc as gqc
import numpy as np
import pytest
from generativeqc._native_cpu_hessian import _numeric_budgets, _options
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.stationary_grid_second import (
    FIELD_COUNT,
    StationaryGridSecondOrder,
)

OH_ATOMS = (("O", (0.0, 0.0, 0.0)), ("H", (1.83303, 0.0, 0.0)))


def test_public_capabilities_expose_second_order_route_and_options() -> None:
    """Callers can discover accepted second-order kwargs via capabilities without private attrs."""
    native_cpu = gqc.Calculator(
        method="pbe0-d3(bj)-uks",
        basis="def2-svp",
        basis_representation="spherical",
        device="cpu",
    )
    assert native_cpu.capabilities.supported_second_order == frozenset(
        {"hvp", "hessian"}
    )
    assert native_cpu.capabilities.second_order_backend == "native_cpu"
    assert {
        "numeric_budget_bytes",
        "response_budget_bytes",
        "max_eri_primitives",
        "max_map_terms",
        "grid_budget_bytes",
        "integral_budget_bytes",
    } <= native_cpu.capabilities.second_order_options

    for method in ("wb97x-uks", "wb97m-v-uks"):
        composite_cpu = gqc.Calculator(
            method=method,
            basis="def2-svp",
            basis_representation="spherical",
            device="cpu",
        )
        assert composite_cpu.capabilities.supported_second_order == frozenset(
            {"hvp", "hessian"}
        )
        assert composite_cpu.capabilities.second_order_backend == "composite_cpu"
        assert "max_nonlocal_pairs" in composite_cpu.capabilities.second_order_options
        for native_only in (
            "numeric_budget_bytes",
            "response_budget_bytes",
            "max_eri_primitives",
            "max_map_terms",
        ):
            assert native_only not in composite_cpu.capabilities.second_order_options

    rhf = gqc.Calculator(method="rhf", basis="sto-3g", device="cpu")
    assert not rhf.capabilities.supported_second_order
    assert rhf.capabilities.second_order_backend is None
    assert rhf.capabilities.second_order_options == frozenset()


def test_numeric_budget_bytes_auto_sizes_when_omitted_and_enforces_explicit_caps() -> (
    None
):
    """Omitting numeric_budget_bytes scales with sub-budgets while preserving 512 MiB default."""
    default_numeric, default_response = _numeric_budgets(None, None)
    assert default_numeric == 512 << 20
    assert default_response == 128 << 20

    # Raising grid + integral budgets without numeric_budget_bytes auto-sizes above their sum.
    opts = _options(
        integral_budget_bytes=8 << 30,
        grid_budget_bytes=24 << 30,
        output_budget_bytes=64 << 20,
        dispersion_budget_bytes=64 << 20,
        solver_options=None,
        numeric_budget_bytes=None,
        response_budget_bytes=None,
    )
    assert opts.numeric_bytes >= (24 << 30) + (8 << 30) + (128 << 20) + (64 << 20)
    assert opts.response_bytes == 128 << 20

    # Raising response_budget_bytes alone also auto-sizes numeric_budget_bytes.
    raised_numeric, raised_response = _numeric_budgets(None, 2 << 30)
    assert raised_response == 2 << 30
    assert raised_numeric >= (2 << 30) + (128 << 20) + (64 << 20) + (64 << 20)

    # Explicit numeric_budget_bytes smaller than response_budget_bytes still fails cleanly.
    with pytest.raises(ValueError, match="response_budget_bytes.*numeric_budget_bytes"):
        _numeric_budgets(32 << 20, None)


def test_native_cpu_hessian_auto_sizes_numeric_budget_and_reports_explicit_shortfall() -> (
    None
):
    """Explicit grid/integral budgets work without numeric_budget_bytes; too-small explicit caps fail pre-SCF."""
    calc = gqc.Calculator(
        method="pbe0-d3(bj)-uks",
        basis="def2-svp",
        basis_representation="spherical",
        device="cpu",
    )
    direction = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)

    # Explicit numeric_budget_bytes below grid + integral still fails pre-SCF with guidance.
    with pytest.raises(
        MemoryError,
        match=r"CPU Hessian aggregate numerical reservation exceeded \(required=\d+, cap=\d+;",
    ):
        calc.hessian_vector_product(
            OH_ATOMS,
            direction,
            charge=0,
            multiplicity=2,
            grid_budget_bytes=24 << 30,
            integral_budget_bytes=8 << 30,
            numeric_budget_bytes=16 << 30,
        )

    # Omitting numeric_budget_bytes succeeds cleanly with large grid + integral budgets.
    res = calc.hessian_vector_product(
        OH_ATOMS,
        direction,
        charge=0,
        multiplicity=2,
        grid_budget_bytes=24 << 30,
        integral_budget_bytes=8 << 30,
    )
    assert res.value.shape == (2, 3)
    assert res.diagnostics["numeric_budget_bytes"] >= (32 << 30)


def test_composite_cpu_default_grid_budget_succeeds_on_oh_and_reports_required_bytes() -> (
    None
):
    """Default composite grid budget admits OH• wb97x-uks at def2-svp (standard grid)."""
    from generativeqc.composite_rks_hessian import CompositeRKSResponse
    from generativeqc_compiler.dft import NativeAO

    calc = gqc.Calculator(
        method="wb97x-uks",
        basis="def2-svp",
        basis_representation="spherical",
        device="cpu",
    )
    direction = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)

    # Tiny explicit grid_budget_bytes reports the required AO workspace size.
    with pytest.raises(
        MemoryError,
        match=r"AO jet/motion workspace exceeds grid_budget_bytes \(required_ao_bytes=\d+, cap=1\)",
    ):
        calc.hessian_vector_product(
            OH_ATOMS,
            direction,
            charge=0,
            multiplicity=2,
            grid_budget_bytes=1,
        )

    # Default grid_budget_bytes (2 GiB) admits OH• def2-svp on the default standard grid
    # without raising MemoryError (previously failed at 128 MiB because ao_bytes ~ 223 MiB).
    atoms = tuple(gqc.Atom.from_value(atom) for atom in OH_ATOMS)
    with calc.prepare_batch(
        [atoms], charges=[0], multiplicities=[2], warm_start=False
    ) as batch:
        batch.execute(strict=True, properties=("energy",))
        with (
            NativeAO(
                atoms,
                basis=calc._basis,
                representation=calc._representation_name,
                charge=0,
                multiplicity=2,
            ) as basis,
            CompositeRKSResponse.from_native(batch, basis) as operator,
        ):
            assert operator.xc_kernel.host_workspace_bytes == 2 << 30
            assert operator.xc_kernel.feature_budget_bytes > 0

    # Verify Calculator.hessian / hessian_vector_product forward the 2 GiB / 2B defaults
    # into the composite CPU route when grid_budget_bytes is omitted.
    forwarded: list[tuple[int, int]] = []

    def capture_composite(
        atoms_arg: object,
        *,
        grid_budget_bytes: int,
        max_nonlocal_pairs: int,
        **_kwargs: object,
    ) -> str:
        forwarded.append((grid_budget_bytes, max_nonlocal_pairs))
        return "ok"

    calc._run_public_rks_second_order = capture_composite  # type: ignore[method-assign]
    assert calc.hessian_vector_product(OH_ATOMS, direction, multiplicity=2) == "ok"
    assert calc.hessian(OH_ATOMS, multiplicity=2) == "ok"
    assert forwarded == [(2 << 30, 2_000_000_000), (2 << 30, 2_000_000_000)]


def test_default_max_nonlocal_pairs_and_actionable_error_message() -> None:
    """Default max_nonlocal_pairs exceeds OH/H2O def2-svp pair counts and reports required pairs on cap."""
    from generativeqc_compiler.method import compile_ks_execution_plan

    for fn in (gqc.Calculator.hessian, gqc.Calculator.hessian_vector_product):
        default_pairs = inspect.signature(fn).parameters["max_nonlocal_pairs"].default
        assert default_pairs >= 2_000_000_000

    method = resolve_method("WB97M-V", spin="unpolarized")
    nonlocal_primitive = next(
        p for p in method.primitives if p.kind == "nonlocal_correlation"
    )
    spec = compile_ks_execution_plan(method).semilocal.functional
    model = StationaryGridSecondOrder(
        spec,
        nonlocal_primitive,
        budget_bytes=64 << 20,
        max_pair_evaluations=4,
    )
    fields = np.zeros((FIELD_COUNT, 4), dtype=np.float64)
    fields[0] = 0.5  # rho > 0
    fields[5] = 1.0  # weight > 0
    direction = np.zeros_like(fields)
    with pytest.raises(
        ValueError,
        match=r"VV10 second-order work exceeds max_nonlocal_pairs \(required=16, cap=4\)",
    ):
        model.evaluate(fields, direction)
