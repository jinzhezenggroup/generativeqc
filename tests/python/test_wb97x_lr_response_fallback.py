"""Exercise the WB97X radial decision and its prepared CUDA replay."""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_wb97x_fitted_lr_response_policy(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    source = tmp_path / "wb97x_lr_response.cpp"
    source.write_text(
        r"""
#include "methods/dft_method_preparation.hpp"
#include "scf/cuda/direct_jk_source_policy.hpp"

using generativeqc::methods::detail::Wb97xLrResponseAction;
using generativeqc::methods::detail::wb97x_lr_response_action;

static_assert(wb97x_lr_response_action(true, true, true) ==
              Wb97xLrResponseAction::KeepFitted);
static_assert(wb97x_lr_response_action(true, true, false) ==
              Wb97xLrResponseAction::PrepareExact);
static_assert(wb97x_lr_response_action(true, false, false) ==
              Wb97xLrResponseAction::KeepFitted);
static_assert(wb97x_lr_response_action(false, true, false) ==
              Wb97xLrResponseAction::RequireFreshPreparation);
static_assert(wb97x_lr_response_action(false, true, true) ==
              Wb97xLrResponseAction::KeepFitted);
using generativeqc::scf::cuda_execution::canonical_lr_source_fits;
constexpr std::size_t values = 524288, inverse = 16384;
static_assert(canonical_lr_source_fits(values, inverse, values + inverse));
static_assert(!canonical_lr_source_fits(values, inverse, values + inverse - 1));
static_assert(!canonical_lr_source_fits(values, inverse, values - 1));
static_assert(!canonical_lr_source_fits(0, inverse, values + inverse));
int main() {}
"""
    )
    root = Path(__file__).resolve().parents[2]
    required_native_cxx.build_executable(
        [source],
        tmp_path / "wb97x_lr_response",
        compile_args=("-std=c++20", f"-I{root / 'src'}", f"-I{root / 'include'}"),
    )


def test_wb97x_erf_response_refusal_pins_the_native_route() -> None:
    if not os.environ.get("GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA"):
        pytest.skip("opt-in native range analytic force gate")
    np = pytest.importorskip("numpy")
    gto = pytest.importorskip("pyscf.gto")
    from generativeqc import (
        BasisProvenance,
        BasisSet,
        BasisShell,
        Calculator,
        ElementBasis,
        GridSpec,
        KsOptions,
    )
    from generativeqc._ks_snapshot import NativeKsSnapshot
    from generativeqc.profiles import canonical_hash

    atoms = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.45)))
    ordinary = (atoms[0], ("H", (0.0, 0.0, 1.65)))
    raw = {"H": [[0, [1.0, 1.0]]]}
    auxiliary = gto.M(atom=atoms, basis=raw, unit="Bohr", verbose=0)
    auxiliary_basis = BasisSet(
        "single-s-h",
        (ElementBasis(1, (BasisShell(0, ("1.0",), (("1.0",),)),)),),
        BasisProvenance(
            "Analytic single-primitive fixture", "1", "CC0-1.0", canonical_hash(raw)
        ),
        representation="spherical",
    )
    with auxiliary.with_range_coulomb(0.3):
        lr_eigenvalues = np.linalg.eigvalsh(auxiliary.intor("int2c2e"))
    full_eigenvalues = np.linalg.eigvalsh(auxiliary.intor("int2c2e"))
    # Place this small fixture at the cutoff without changing the admission
    # rule. The match is independent of rounding to either side of the cutoff.
    cutoff = float(lr_eigenvalues[0] / lr_eigenvalues[-1])
    assert full_eigenvalues[0] / full_eigenvalues[-1] > cutoff
    calc = Calculator(
        method="wb97x-rks",
        basis="sto-3g",
        auxiliary_basis=auxiliary_basis,
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda",
        density_fitting_relative_threshold=cutoff,
        precision="fp64",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec.treutler(2)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    energy = calc.singlepoint(atoms, properties=("energy",))
    with calc.prepare_batch([atoms], warm_start=False) as batch:
        (forces,) = batch.execute(properties=("energy", "forces"), strict=True).items
        with closing(NativeKsSnapshot(batch, 0)) as snapshot:
            assert not snapshot.range_density_fitted
        (moved,) = batch.execute(
            [[pos for _, pos in ordinary]], properties=("energy",), strict=True
        ).items
    assert forces.converged and np.isfinite(forces.forces).all()
    assert energy.energy == pytest.approx(forces.energy, abs=1e-10)
    assert {
        value.ks_diagnostic.range_exchange_route for value in (energy, forces, moved)
    } == {"exact"}

    with calc.prepare_batch([ordinary], warm_start=False) as batch:
        (good,) = batch.execute(properties=("energy", "forces"), strict=True).items
        assert good.ks_diagnostic.range_exchange_route == "fitted"
        (refused,) = batch.execute(
            [[pos for _, pos in atoms]], properties=("energy",)
        ).items
        assert not refused.succeeded
        assert "prepare the new geometry" in refused.status_detail
        (recovered,) = batch.execute(
            [[pos for _, pos in ordinary]], properties=("energy", "forces"), strict=True
        ).items
        assert recovered.ks_diagnostic.range_exchange_route == "fitted"


def test_wb97x_ordinary_direct_recomputes_each_lr_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if os.environ.get("GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA") != "1":
        pytest.skip("opt-in native range analytic force gate")

    from generativeqc import Calculator, GridSpec, KsOptions

    # Separate water monomers provide a compact through-p Direct workload
    # above the reuse grid/work thresholds.
    atoms = tuple(
        (symbol, (x + displacement, y, z))
        for displacement in (0.0, 7.0, 14.0, 21.0)
        for symbol, (x, y, z) in (
            ("O", (0.0, 0.0, 0.0)),
            ("H", (1.42, 0.0, 1.10)),
            ("H", (-1.42, 0.0, 1.10)),
        )
    )
    journal = tmp_path / "direct-lr.jsonl"
    monkeypatch.setenv("GENERATIVEQC_DF_TRACE", str(journal))
    monkeypatch.setenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES", "1")
    monkeypatch.setenv("GENERATIVEQC_KS_RANGE_RESIDENT_VALUES", "0")
    calc = Calculator(
        method="wb97x-rks",
        device="cuda",
        basis="sto-3g",
        basis_representation="spherical",
        density_fitting="none",
        precision="fp64",
        ks_options=KsOptions(grid=GridSpec.treutler(5)),
    )
    result = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert result.converged and result.fock_builds is not None
    assert result.ks_diagnostic.grid_points >= 65536
    assert result.ks_diagnostic.range_exchange_route == "exact"
    records = [
        row
        for line in journal.read_text().splitlines()
        if (row := json.loads(line)).get("operation") == "cuda_lr_eri_action"
    ]
    assert len(records) == result.fock_builds
    for row in records:
        assert row["valid"] and row["counters"]["canonical_values_visited"] > 0
        names = [region["name"] for region in row["regions"]]
        assert any(name.startswith("lr_direct_recompute/") for name in names)
        assert all("replay" not in name for name in names)

    # Unset automatic mode preserves numerical parity on all GPUs (replaying
    # combined canonical ERIs on low-FP64 high-SM devices, recomputing on
    # full-rate FP64 devices).
    np = pytest.importorskip("numpy")
    monkeypatch.delenv("GENERATIVEQC_KS_RANGE_RESIDENT_VALUES", raising=False)
    monkeypatch.delenv("GENERATIVEQC_DF_TRACE", raising=False)
    auto_calc = Calculator(
        method="wb97x-rks",
        device="cuda",
        basis="sto-3g",
        basis_representation="spherical",
        density_fitting="none",
        precision="fp64",
        ks_options=KsOptions(grid=GridSpec.treutler(5)),
    )
    auto_result = auto_calc.singlepoint(atoms, properties=("energy", "forces"))
    assert auto_result.converged
    assert abs(auto_result.energy - result.energy) < 1e-11
    assert (
        np.max(np.abs(np.asarray(auto_result.forces) - np.asarray(result.forces)))
        < 1e-9
    )


def test_wb97x_erf_response_refusal_replays_canonical_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Qualify cold fitted-LR refusal replay parity, trace counters, and DF-budget exclusion."""
    if os.environ.get("GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA") != "1":
        pytest.skip("opt-in native range analytic force gate")
    np = pytest.importorskip("numpy")
    gto = pytest.importorskip("pyscf.gto")
    from generativeqc import (
        BasisProvenance,
        BasisSet,
        BasisShell,
        Calculator,
        ElementBasis,
        GridSpec,
        KsOptions,
    )
    from generativeqc.profiles import canonical_hash

    # Two separated water monomers with def2-svp (50 Cartesian AOs, through-d) and
    # Treutler-5 grid (>= 65,536 points) satisfy the unbudgeted replay domain.
    atoms = tuple(
        (symbol, (x + displacement, y, z))
        for displacement in (0.0, 7.0)
        for symbol, (x, y, z) in (
            ("O", (0.0, 0.0, 0.0)),
            ("H", (1.42, 0.0, 1.10)),
            ("H", (-1.42, 0.0, 1.10)),
        )
    )
    sym_to_z = {"H": 1, "O": 8}
    raw = {}
    elements = []
    for sym in ("H", "O"):
        loaded = gto.basis.load("def2-universal-jkfit", sym)
        raw[sym] = loaded
        shells = []
        for entry in loaded:
            rows = entry[1:]
            exps = tuple(repr(float(r[0])) for r in rows)
            coeffs = tuple(
                tuple(repr(float(r[1 + k])) for r in rows)
                for k in range(len(rows[0]) - 1)
            )
            shells.append(BasisShell(int(entry[0]), exps, coeffs))
        elements.append(ElementBasis(sym_to_z[sym], tuple(shells)))
    auxiliary_basis = BasisSet(
        "def2-universal-jkfit",
        tuple(elements),
        BasisProvenance(
            "PySCF def2-universal-jkfit", "1", "CC0-1.0", canonical_hash(raw)
        ),
        representation="spherical",
    )
    aux_mol = gto.M(
        atom=list(atoms),
        basis="def2-universal-jkfit",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    full_eigs = np.linalg.eigvalsh(aux_mol.intor("int2c2e"))
    with aux_mol.with_range_coulomb(0.3):
        lr_eigs = np.linalg.eigvalsh(aux_mol.intor("int2c2e"))
    full_ratios = full_eigs / float(full_eigs[-1])
    lr_ratios = lr_eigs / float(lr_eigs[-1])
    cutoff = next(
        float(r)
        for r in lr_ratios
        if 1e-11 <= float(r) <= 1e-7
        and float(np.min(np.abs(full_ratios - float(r)))) > 1e-10
    )

    def run_case(
        name: str, *, resident_env: str | None, df_budget: int = 0
    ) -> tuple[Any, list[dict[str, Any]]]:
        journal = tmp_path / f"{name}.jsonl"
        monkeypatch.setenv("GENERATIVEQC_DF_TRACE", str(journal))
        if resident_env is None:
            monkeypatch.delenv("GENERATIVEQC_KS_RANGE_RESIDENT_VALUES", raising=False)
        else:
            monkeypatch.setenv("GENERATIVEQC_KS_RANGE_RESIDENT_VALUES", resident_env)
        kwargs: dict[str, object] = {
            "method": "wb97x-rks",
            "basis": "def2-svp",
            "auxiliary_basis": auxiliary_basis,
            "basis_representation": "spherical",
            "device": "cuda",
            "density_fitting": "cuda",
            "density_fitting_relative_threshold": cutoff,
            "precision": "fp64",
            "initial_guess": None,
            "ks_options": KsOptions(grid=GridSpec.treutler(5)),
            "energy_tolerance": 1e-11,
            "density_tolerance": 1e-9,
        }
        if df_budget:
            kwargs["density_fitting_memory_budget_bytes"] = df_budget
        calc = Calculator(**kwargs)
        result = calc.singlepoint(atoms, properties=("energy", "forces"))
        records = [
            row
            for line in journal.read_text().splitlines()
            if (row := json.loads(line)).get("operation") == "cuda_lr_eri_action"
        ]
        return result, records

    uncached, uncached_records = run_case("uncached", resident_env="0")
    cached, cached_records = run_case("cached", resident_env=None)
    budgeted, budgeted_records = run_case(
        "budgeted", resident_env=None, df_budget=1 << 30
    )

    for res in (uncached, cached, budgeted):
        assert res.converged and res.fock_builds is not None
        assert res.ks_diagnostic.grid_points >= 65536
        assert res.ks_diagnostic.range_exchange_route == "exact"

    assert cached.fock_builds == uncached.fock_builds
    assert len(cached_records) == cached.fock_builds
    assert len(uncached_records) == uncached.fock_builds
    assert abs(cached.energy - uncached.energy) < 1e-11
    assert (
        np.max(np.abs(np.asarray(cached.forces) - np.asarray(uncached.forces))) < 1e-9
    )
    assert abs(budgeted.energy - uncached.energy) < 1e-11

    for row in uncached_records:
        assert row["valid"]
        assert row["counters"].get("gpu_cached_values", 0) == 0
        assert row["counters"]["recurrence_evaluations"] > 0
    for row in cached_records:
        assert row["valid"] and row["source_backed"]
        visited = row["counters"]["canonical_values_visited"]
        assert visited > 0
        assert row["counters"]["gpu_cached_values"] == visited
        assert row["counters"]["recurrence_evaluations"] == 0
        assert any(r["name"].startswith("lr_gpu_replay/") for r in row["regions"])
    for row in budgeted_records:
        assert row["valid"]
        assert row["counters"].get("gpu_cached_values", 0) == 0
        assert row["counters"]["recurrence_evaluations"] > 0
