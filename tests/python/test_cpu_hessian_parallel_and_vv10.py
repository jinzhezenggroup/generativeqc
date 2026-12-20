"""Regression tests for Issue #3777: multi-threaded CPU Hessian & native VV10 second-order.

Covers externally observable behavior:
1. Native C++ CPU analytic Hessian 1-thread vs multi-thread parity (< 1e-10 Eh/bohr^2)
   and invariant work counts across physical-point (PBE0-D3(BJ)-UKS) and linked-AD
   (B3LYP-RKS) paths, plus clean serial fallback under exact-minimum host budgets.
2. Native C++ VV10/rVV10 second-order pair kernel parity (< 1e-12) against the
   compiler's pure-Python reference evaluator, plus strict memory-budget enforcement.
3. Public CPU wB97M-V coupled response & Hessian with a separate coarser
   ``nonlocal_grid`` (both RKS and open-shell UKS) matching central finite
   differences of analytic forces (< 1e-6 Eh/bohr^2) with reduced pair work.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions, _native
from generativeqc import composite_rks_hessian as crh
from generativeqc._dft_gradient import NativeAO
from generativeqc.response_solver import GMRESOptions
from generativeqc_compiler.common.nonlocal_correlation import NonlocalCorrelationSpec
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.nonlocal_correlation import (
    NonlocalCorrelationPrimitive,
)
from generativeqc_compiler.method.stationary_grid_second import (
    StationaryGridSecondOrder,
)

if TYPE_CHECKING:
    from pathlib import Path

SMALL_GRID = GridSpec(radial_points=10, angular_polar=5, angular_azimuth=10)
COARSE_NL_GRID = GridSpec(radial_points=6, angular_polar=3, angular_azimuth=6)


def _run_native_cpu_hessian_subprocess(
    method: str,
    multiplicity: int,
    threads: int,
    *,
    numeric_budget_bytes: int | None = None,
) -> dict[str, object]:
    """Run a public CPU Hessian in a fresh process with pinned thread count."""
    script = f"""
import json
import numpy as np
from generativeqc import Atom, Calculator, GridSpec, KsOptions

atoms = (
    Atom(8, (0.0, 0.0, 0.0)),
    Atom(1, (0.0, 1.43042809, 1.10715266)),
    Atom(1, (0.0, -1.43042809, 1.10715266)),
)
nb = {numeric_budget_bytes!r}
hess_extra = {{"numeric_budget_bytes": nb}} if nb is not None else {{}}
calc = Calculator(
    method={method!r},
    basis="sto-3g",
    device="cpu",
    ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    energy_tolerance=1e-12,
    density_tolerance=1e-10,
    max_iterations=200,
)
try:
    result = calc.hessian(atoms, multiplicity={multiplicity}, **hess_extra)
    hessian = np.asarray(result.matrix, dtype=np.float64)
    diag = dict(result.diagnostics)
    payload = {{
        "hessian": hessian.tolist(),
        "numeric_reservation_bytes": int(diag["numeric_reservation_bytes"]),
        "first_eri_primitives": int(diag["first_eri_primitives"]),
        "curvature_eri_primitives": int(diag["curvature_eri_primitives"]),
        "response_xc_point_visits": int(diag["response_xc_point_visits"]),
        "curvature_xc_point_visits": int(diag["curvature_xc_point_visits"]),
        "source_xc_point_visits": int(diag["source_xc_point_visits"]),
    }}
    print("ISSUE3777_JSON:" + json.dumps(payload))
finally:
    calc.clear_cache()
"""
    env = os.environ.copy()
    env["GENERATIVEQC_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    output = subprocess.check_output(
        [sys.executable, "-c", script],
        env=env,
        text=True,
    )
    for line in output.splitlines():
        if line.startswith("ISSUE3777_JSON:"):
            return json.loads(line[len("ISSUE3777_JSON:") :])
    raise AssertionError(f"missing structured result in subprocess output:\n{output}")


@pytest.mark.parametrize(
    ("method", "multiplicity"),
    (
        ("pbe0-d3(bj)-uks", 1),
        ("b3lyp-rks", 1),
    ),
)
def test_native_cpu_hessian_multithread_matches_single_thread(
    method: str,
    multiplicity: int,
) -> None:
    """Multi-threaded native CPU Hessian must match 1-thread execution tightly."""
    serial = _run_native_cpu_hessian_subprocess(method, multiplicity, threads=1)
    parallel = _run_native_cpu_hessian_subprocess(method, multiplicity, threads=8)
    h_serial = np.asarray(serial["hessian"], dtype=np.float64)
    h_parallel = np.asarray(parallel["hessian"], dtype=np.float64)
    np.testing.assert_allclose(h_parallel, h_serial, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(h_parallel, h_parallel.T, atol=1e-8, rtol=0.0)
    for counter in (
        "first_eri_primitives",
        "curvature_eri_primitives",
        "response_xc_point_visits",
        "curvature_xc_point_visits",
        "source_xc_point_visits",
    ):
        assert parallel[counter] == serial[counter]


def test_native_cpu_hessian_tight_budget_falls_back_cleanly() -> None:
    """At exact-minimum numeric budget, multi-thread config must bound scratch and pass."""
    serial = _run_native_cpu_hessian_subprocess("pbe0-d3(bj)-uks", 1, threads=1)
    required_numeric_bytes = int(serial["numeric_reservation_bytes"])
    tight = _run_native_cpu_hessian_subprocess(
        "pbe0-d3(bj)-uks",
        1,
        threads=8,
        numeric_budget_bytes=required_numeric_bytes,
    )
    np.testing.assert_allclose(
        np.asarray(tight["hessian"], dtype=np.float64),
        np.asarray(serial["hessian"], dtype=np.float64),
        atol=1e-10,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("variant", "b_str", "c_str"),
    (
        ("vv10", "6.0", "0.01"),
        ("rvv10", "6.3", "0.0093"),
    ),
)
def test_native_nonlocal_second_order_matches_python_reference(
    variant: str,
    b_str: str,
    c_str: str,
) -> None:
    """Native C++ VV10/rVV10 second-order kernel must match compiler AD reference."""
    method = resolve_method("WB97M-V", spin="unpolarized")
    nl_primitive = NonlocalCorrelationPrimitive(
        NonlocalCorrelationSpec(variant, Fraction(b_str), Fraction(c_str)),
        Fraction(1),
    )
    rng = np.random.default_rng(20261220)
    count = 96
    fields = np.empty((9, count), dtype=np.float64)
    fields[0] = rng.uniform(1e-3, 0.4, size=count)
    fields[1:4] = rng.normal(0.0, 0.08, size=(3, count))
    fields[4] = rng.uniform(0.05, 0.3, size=count)
    fields[5] = rng.uniform(0.01, 0.5, size=count)
    fields[6:9] = rng.normal(0.0, 1.5, size=(3, count))
    direction = rng.normal(0.0, 0.02, size=fields.shape)

    provider = crh._NativeNonlocalPairProvider(_native.load_library(), nl_primitive)
    py_model = StationaryGridSecondOrder(
        method.primitives[0].functional,
        nl_primitive,
        nonlocal_provider=None,
    )
    native_model = StationaryGridSecondOrder(
        method.primitives[0].functional,
        nl_primitive,
        nonlocal_provider=provider,
    )

    py_out = py_model.evaluate_nonlocal(fields, direction)
    native_out = native_model.evaluate_nonlocal(fields, direction)
    assert native_out.energy == pytest.approx(py_out.energy, abs=1e-13, rel=0.0)
    np.testing.assert_allclose(
        native_out.coefficients, py_out.coefficients, atol=1e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        native_out.directional_coefficients,
        py_out.directional_coefficients,
        atol=1e-12,
        rtol=0.0,
    )
    assert native_out.pair_evaluations == count * count

    # Tight budget must fail deterministically before native allocation.
    nl_fields = np.ascontiguousarray(fields[[0, 1, 2, 3, 5, 6, 7, 8]], dtype=np.float64)
    nl_dir = np.ascontiguousarray(direction[[0, 1, 2, 3, 5, 6, 7, 8]], dtype=np.float64)
    with pytest.raises(MemoryError, match="VV10 native second-order workspace"):
        provider.evaluate(nl_fields, nl_dir, budget_bytes=64)


@pytest.fixture(scope="module")
def _wb97mv_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("wb97mv_split_grid_cache")


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    (
        ("wb97m-v-rks", 0, 1),
        ("wb97m-v-uks", 1, 2),
    ),
)
def test_wb97mv_separate_nonlocal_grid_matches_force_fd_and_reduces_pairs(
    method: str,
    charge: int,
    multiplicity: int,
    _wb97mv_cache: Path,
) -> None:
    """Separate coarser nonlocal_grid works in coupled CPKS + Hessian and matches FD."""
    atoms = [Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.15, 0.13, 1.6))]
    split_calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=SMALL_GRID, nonlocal_grid=COARSE_NL_GRID),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
    )
    same_calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=SMALL_GRID),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
    )
    try:
        assert split_calc.ks_options.has_separate_nonlocal_grid
        assert split_calc.second_order_capabilities == frozenset(("hvp", "hessian"))

        # Confirm reduced nonlocal pair work on the coarser nonlocal_grid.
        pair_counts: dict[str, int] = {}
        for label, calc in (("same", same_calc), ("split", split_calc)):
            with calc.prepare_batch(
                [atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                warm_start=False,
            ) as batch:
                batch.execute(strict=True, properties=("energy",))
                with (
                    NativeAO(
                        atoms,
                        basis=calc._basis,
                        representation=calc._representation_name,
                        charge=charge,
                        multiplicity=multiplicity,
                    ) as basis,
                    crh.CompositeRKSResponse.from_native(batch, basis) as operator,
                ):
                    pair_counts[label] = int(
                        operator.xc_kernel.statistics["pair_evaluations"]
                    )
        assert pair_counts["split"] < pair_counts["same"]

        # Full analytic Hessian on separate nonlocal_grid vs central FD of forces.
        result = split_calc.hessian(
            atoms,
            charge=charge,
            multiplicity=multiplicity,
            cache=_wb97mv_cache,
            solver_options=GMRESOptions(atol=1e-12, rtol=1e-11),
        )
        hessian = np.asarray(result.matrix, dtype=np.float64)
        np.testing.assert_allclose(hessian, hessian.T, atol=2e-7, rtol=0.0)

        step = 1e-4
        fd_hessian = np.zeros_like(hessian)
        pos0 = np.array([a.position for a in atoms], dtype=np.float64)
        zs = [a.atomic_number for a in atoms]
        for coord in range(6):
            disp = np.zeros_like(pos0)
            disp[coord // 3, coord % 3] = step
            f_plus = split_calc.singlepoint(
                [Atom(z, tuple(p)) for z, p in zip(zs, pos0 + disp, strict=True)],
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy", "forces"),
            )
            f_minus = split_calc.singlepoint(
                [Atom(z, tuple(p)) for z, p in zip(zs, pos0 - disp, strict=True)],
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy", "forces"),
            )
            assert f_plus.converged and f_minus.converged
            fd_hessian[:, coord] = -(
                np.asarray(f_plus.forces).reshape(-1)
                - np.asarray(f_minus.forces).reshape(-1)
            ) / (2.0 * step)
        fd_hessian = 0.5 * (fd_hessian + fd_hessian.T)
        np.testing.assert_allclose(hessian, fd_hessian, atol=1e-6, rtol=0.0)
    finally:
        split_calc.clear_cache()
        same_calc.clear_cache()
