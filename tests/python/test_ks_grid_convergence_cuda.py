"""Qualify Standard and strict CUDA KS stopping on the same explicit grids."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest
from generativeqc import Calculator, GridSpec, KsOptions

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1",
    reason="allocated CUDA KS stopping qualification with independent GPU4PySCF",
)


@pytest.mark.parametrize(
    "method,xc,xc_level,vv10_level",
    (
        ("pbe-rks", "PBE", 3, None),
        ("pbe-rks", "PBE", 5, None),
        ("m06-2x-rks", "M06-2X", 4, None),
        ("wb97m-v-rks", "WB97M_V", 4, 3),
        ("wb97m-v-rks", "WB97M_V", 3, 4),
    ),
)
def test_grid_preserves_standard_orbital_stopping_and_strict_opt_out(
    method: str,
    xc: str,
    xc_level: int,
    vv10_level: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cupy as cp
    from gpu4pyscf.dft import rks
    from pyscf import gto, lib

    from benchmarks.readme_defaults_accuracy import errors

    lib.num_threads(1)
    atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, 1.8)),
        ("H", (1.7, 0.0, -0.6)),
    ]
    molecule = gto.M(atom=atoms, unit="Bohr", basis="def2-svp", cart=False, verbose=0)
    reference = rks.RKS(molecule)
    reference.xc = xc
    reference.grids.level = xc_level
    if vv10_level is not None:
        reference.nlcgrids.level = vv10_level
    reference.small_rho_cutoff = 0
    reference.conv_tol = 1e-12
    reference.conv_tol_grad = 1e-9
    reference.max_cycle = 150
    reference.kernel()
    assert reference.converged
    gradient = reference.nuc_grad_method()
    gradient.grid_response = True
    oracle = {
        "energy": float(reference.e_tot),
        "forces": -cp.asnumpy(gradient.kernel()),
    }

    # Standard convergence needs the mandatory canonical proof even when the
    # independent optional AO probe is disabled.
    monkeypatch.setenv("GENERATIVEQC_KS_EARLY_FINAL_PROBE", "0")
    for policy in ("standard", "strict"):
        if policy == "standard":
            monkeypatch.delenv("GENERATIVEQC_CUDA_KS_CONVERGENCE", raising=False)
        else:
            monkeypatch.setenv("GENERATIVEQC_CUDA_KS_CONVERGENCE", "strict")
        trace = tmp_path / f"{policy}.jsonl"
        monkeypatch.setenv("GENERATIVEQC_DF_PROGRESS_TRACE", str(trace))
        calculator = Calculator(
            method=method,
            device="cuda",
            basis="def2-svp",
            basis_representation="spherical",
            density_fitting="none",
            ks_options=KsOptions(
                grid=GridSpec.treutler(xc_level),
                nonlocal_grid=(
                    GridSpec.treutler(vv10_level) if vv10_level is not None else None
                ),
            ),
        )
        try:
            assert calculator._energy_tolerance == 1e-9
            assert calculator._density_tolerance == 1e-5
            with calculator.prepare_batch([atoms], warm_start=False) as owner:
                result = owner.execute(
                    strict=True, properties=("energy", "forces")
                ).items[0]
                assert result.converged and result.executed_backend == "cuda"
                assert errors(result.energy, result.forces, oracle, len(atoms))[
                    "passed"
                ]
        finally:
            calculator.clear_cache()

        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        checked_orbital_gradient = any(
            row.get("key") == "physical_orbital_gradient_checks"
            and row.get("value", 0) > 0
            for row in rows
        )
        assert checked_orbital_gradient == (policy == "standard")
