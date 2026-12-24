"""Tests for Slice 5: explicit periodic ResourceBudget byte accounting and fail-closed admission."""

from __future__ import annotations

import generativeqc as gqc
import numpy as np
import pytest
from generativeqc import Atom, Cell, ResourceBudget
from generativeqc.ecp import load_ecp_basis
from generativeqc.periodic import KPointSampling, OccupationMetadata

pytestmark = [pytest.mark.filterwarnings("ignore::UserWarning")]


def _h2_cell(a: float = 6.2) -> Cell:
    return Cell(
        atoms=(("H", (0.0, 0.0, 0.0)), ("H", (1.45, 0.0, 0.0))),
        lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
    )


def _he_h_doublet_cell(a: float = 6.4) -> Cell:
    return Cell(
        atoms=(("He", (0.0, 0.0, 0.0)), ("H", (2.1, 0.2, 0.1))),
        lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
        multiplicity=2,
    )


def _cuda_periodic_available(method: str = "pbe-rks") -> bool:
    try:
        basis = None if method == "gfn2-xtb" else "sto-3g"
        calc = gqc.Calculator(method, device="cuda", basis=basis)
    except (RuntimeError, NotImplementedError, ValueError, OSError):
        return False
    return bool(calc.capabilities.periodic.supported)


def test_periodic_estimate_resources_scaling_and_itemization() -> None:
    """Verify itemized byte accounting and monotonic scaling across periodic DFT & GFN2."""
    cell = _h2_cell()
    kpts_2 = KPointSampling.monkhorst_pack((2, 1, 1))

    # Periodic PBE-RKS: single Cell and list of Cells both work and match.
    pbe = gqc.Calculator("pbe-rks", basis="sto-3g", device="cpu")
    plan_single = pbe.estimate_resources(
        cell, properties=("energy",)
    ).require_feasible()
    plan_list = pbe.estimate_resources(
        [cell], properties=("energy",)
    ).require_feasible()
    assert plan_single.peak_bytes["host"] == plan_list.peak_bytes["host"]
    assert plan_single.peak_bytes["host"] > 0

    # Forces+stress reserves derivative workspace above energy-only.
    plan_deriv = pbe.estimate_resources(
        cell, properties=("energy", "forces", "stress")
    ).require_feasible()
    assert plan_deriv.peak_bytes["host"] > plan_single.peak_bytes["host"]

    # k-point complex Bloch tensors exceed Gamma-only real tensors.
    plan_k = pbe.estimate_resources(
        cell, kpoints=kpts_2, properties=("energy", "forces", "stress")
    ).require_feasible()
    assert plan_k.peak_bytes["host"] > plan_deriv.peak_bytes["host"]

    # Global/screened hybrid EXX tensors exceed semilocal PBE.
    for hybrid in ("pbe0-rks", "hse06-rks"):
        hcalc = gqc.Calculator(hybrid, basis="sto-3g", device="cpu")
        plan_h = hcalc.estimate_resources(
            cell, kpoints=kpts_2, properties=("energy", "forces")
        ).require_feasible()
        assert plan_h.peak_bytes["host"] > plan_k.peak_bytes["host"]

    # Spin-polarized UKS reserves spin-doubled SCF/XC buffers above RKS.
    uks = gqc.Calculator("pbe-uks", basis="sto-3g", device="cpu")
    plan_uks = uks.estimate_resources(
        _he_h_doublet_cell(), kpoints=kpts_2, properties=("energy",)
    ).require_feasible()
    plan_rks_same_k = pbe.estimate_resources(
        cell, kpoints=kpts_2, properties=("energy",)
    ).require_feasible()
    assert plan_uks.peak_bytes["host"] > plan_rks_same_k.peak_bytes["host"]

    # Periodic D4 dispersion and ECP add explicit itemized buffers.
    d4 = gqc.Calculator("pbe-d4-rks", basis="sto-3g", device="cpu")
    plan_d4 = d4.estimate_resources(cell, properties=("energy",)).require_feasible()
    d4_names = {est.name for est in plan_d4.requests[0].candidates[0].estimates}
    assert "periodic_dft_dispersion_workspace" in d4_names

    si_cell = Cell(
        atoms=(("Si", (0.0, 0.0, 0.0)), ("H", (1.6, 1.6, 1.6))),
        lattice=((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)),
    )
    ecp_calc = gqc.Calculator("pbe-rks", basis=load_ecp_basis("lanl2dz"), device="cpu")
    plan_ecp = ecp_calc.estimate_resources(
        si_cell,
        properties=("energy",),
        occupations=OccupationMetadata.fermi_dirac(electronic_temperature_k=300.0),
    ).require_feasible()
    ecp_names = {est.name for est in plan_ecp.requests[0].candidates[0].estimates}
    assert "periodic_dft_ecp_workspace" in ecp_names

    # Periodic GFN2-xTB.
    gfn2 = gqc.Calculator("gfn2-xtb", device="cpu")
    plan_gfn2_e = gfn2.estimate_resources(
        cell, properties=("energy",)
    ).require_feasible()
    plan_gfn2_f = gfn2.estimate_resources(
        cell, properties=("energy", "forces", "stress")
    ).require_feasible()
    assert plan_gfn2_f.peak_bytes["host"] > plan_gfn2_e.peak_bytes["host"] > 0


def test_periodic_resource_budget_fail_closed_and_admitted_cpu() -> None:
    """Verify ResourceBudget fails closed with MemoryError before SCF and succeeds when feasible."""
    cell = _h2_cell()
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))

    for method, basis, use_kpts in (
        ("pbe-rks", "sto-3g", kpts),
        ("hse06-rks", "sto-3g", kpts),
        ("gfn2-xtb", None, None),
    ):
        probe = gqc.Calculator(method, device="cpu", basis=basis)
        plan = probe.estimate_resources(
            cell, kpoints=use_kpts, properties=("energy", "forces")
        ).require_feasible()
        host_peak = plan.peak_bytes["host"]

        # Zero-byte budget fails closed with MemoryError.
        zero_calc = gqc.Calculator(
            method,
            device="cpu",
            basis=basis,
            resource_budget=ResourceBudget(host_bytes=0),
        )
        with pytest.raises(MemoryError):
            zero_calc.singlepoint(
                cell, kpoints=use_kpts, properties=("energy", "forces")
            )

        # Tight budget 1 byte below peak fails closed with MemoryError.
        short_calc = gqc.Calculator(
            method,
            device="cpu",
            basis=basis,
            resource_budget=ResourceBudget(host_bytes=host_peak - 1),
        )
        with pytest.raises(MemoryError):
            short_calc.singlepoint(
                cell, kpoints=use_kpts, properties=("energy", "forces")
            )

        # Headroom reserve pushing effective cap below peak fails closed.
        headroom_calc = gqc.Calculator(
            method,
            device="cpu",
            basis=basis,
            resource_budget=ResourceBudget(
                host_bytes=host_peak, headroom_fraction=0.10
            ),
        )
        with pytest.raises(MemoryError):
            headroom_calc.singlepoint(
                cell, kpoints=use_kpts, properties=("energy", "forces")
            )

        # Exact peak budget succeeds and matches unbudgeted reference.
        ok_calc = gqc.Calculator(
            method,
            device="cpu",
            basis=basis,
            resource_budget=ResourceBudget(host_bytes=host_peak),
        )
        res_ok = ok_calc.singlepoint(
            cell, kpoints=use_kpts, properties=("energy", "forces")
        )
        res_ref = probe.singlepoint(
            cell, kpoints=use_kpts, properties=("energy", "forces")
        )
        assert res_ok.converged
        assert np.isclose(res_ok.energy, res_ref.energy, atol=1e-12)
        assert res_ok.forces is not None and res_ref.forces is not None
        assert np.allclose(res_ok.forces, res_ref.forces, atol=1e-12)


def test_periodic_estimate_resources_validation_guards() -> None:
    """Verify invalid kpoints/occupations, mixed batches, and unadmitted methods fail closed."""
    cell = _h2_cell()
    finite_h2 = [Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.4))]
    pbe = gqc.Calculator("pbe-rks", basis="sto-3g", device="cpu")

    with pytest.raises(ValueError, match="kpoints"):
        pbe.estimate_resources([finite_h2], kpoints=KPointSampling.gamma())
    with pytest.raises(ValueError, match="occupations"):
        pbe.estimate_resources(
            [finite_h2],
            occupations=OccupationMetadata.fermi_dirac(electronic_temperature_k=300.0),
        )
    with pytest.raises(NotImplementedError, match="mix"):
        pbe.estimate_resources([cell, finite_h2])

    for unadmitted in ("rhf", "cam-b3lyp-rks"):
        other = gqc.Calculator(unadmitted, basis="sto-3g", device="cpu")
        with pytest.raises(NotImplementedError):
            other.estimate_resources(cell)


def test_periodic_resource_accounting_exact_topology_and_df_budget() -> None:
    """Verify exact contraction rows, explicit Shell bases, Treutler grid, GFN2 layout, and DF budget."""
    import json

    from generativeqc import Primitive, Shell
    from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis

    cell = _h2_cell()

    # 1. General-contraction BasisShell with 2 contraction rows per H must yield 4 AOs.
    gen_basis = BasisSet(
        name="custom-2row-s",
        elements=(
            ElementBasis(
                atomic_number=1,
                shells=(
                    BasisShell(
                        angular_momentum=0,
                        exponents=("3.42525091", "0.62391373", "0.16885540"),
                        coefficients=(
                            ("0.15432897", "0.53532814", "0.44463454"),
                            ("0.0", "0.0", "1.0"),
                        ),
                    ),
                ),
            ),
        ),
        provenance=BasisProvenance(
            source="unit-test",
            version="1",
            license="MIT",
            checksum="0" * 64,
        ),
        representation="cartesian",
    )
    calc_gen = gqc.Calculator("pbe-rks", basis=gen_basis, device="cpu")
    plan_gen = calc_gen.estimate_resources(cell).require_feasible()
    topo_gen = json.loads(plan_gen.requests[0].identity.topology)
    assert topo_gen["max_nbf"] == 4
    # Treutler(3) for 2 H atoms has far more than 2 points (not 3*0*0=1).
    assert topo_gen["grid_points"] > 1000
    # Even-tempered aux basis for s-only orbital basis generates both s and p channels.
    assert topo_gen["max_naux"] > 4

    # 2. Explicit Sequence[Shell] with 6 s shells per H -> 12 AOs.
    explicit_shells = tuple(
        Shell(
            atom_index=atom_idx,
            angular_momentum=0,
            primitives=(Primitive(exponent=0.5 * (k + 1), coefficient=1.0),),
        )
        for atom_idx in (0, 1)
        for k in range(6)
    )
    calc_shells = gqc.Calculator("pbe-rks", basis=explicit_shells, device="cpu")
    plan_shells = calc_shells.estimate_resources(cell).require_feasible()
    topo_shells = json.loads(plan_shells.requests[0].identity.topology)
    assert topo_shells["max_nbf"] == 12

    # 3. Insufficient density_fitting_memory_budget_bytes marks plan infeasible.
    calc_tiny_df = gqc.Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting_memory_budget_bytes=1,
    )
    plan_tiny_df = calc_tiny_df.estimate_resources(cell)
    assert plan_tiny_df.status == "infeasible"
    assert plan_tiny_df.diagnostic is not None
    assert "density_fitting_memory_budget_bytes" in plan_tiny_df.diagnostic

    # 4. GFN2-xTB charges 13 nbf^2 one-electron matrices (4 + 3 dipole + 6 quadrupole)
    #    and 18 doubles/pair Ewald multipole matrices.
    calc_gfn2 = gqc.Calculator("gfn2-xtb", device="cpu")
    plan_gfn2 = calc_gfn2.estimate_resources(cell).require_feasible()
    est_by_name = {
        e.name: e.bytes for e in plan_gfn2.requests[0].candidates[0].estimates
    }
    assert est_by_name["periodic_gfn2_one_electron"] >= 13 * 2 * 2 * 8
    assert est_by_name["periodic_gfn2_multipole_ewald"] >= 8 * 8 * 18 * 8


@pytest.mark.parametrize(
    ("method", "basis", "use_kpts"),
    [
        ("pbe-rks", "sto-3g", KPointSampling.monkhorst_pack((2, 1, 1))),
        ("hse06-rks", "sto-3g", KPointSampling.monkhorst_pack((2, 1, 1))),
        ("gfn2-xtb", None, None),
    ],
)
def test_periodic_resource_budget_cuda_admission(
    method: str,
    basis: str | None,
    use_kpts: KPointSampling | None,
) -> None:
    """Verify real-GPU CUDA device_bytes/per_device_bytes ResourceBudget admission."""
    if not _cuda_periodic_available(method):
        pytest.skip(f"CUDA periodic backend not available for {method}")
    cell = _h2_cell()
    probe = gqc.Calculator(method, device="cuda", basis=basis)
    plan = probe.estimate_resources(
        cell, kpoints=use_kpts, properties=("energy", "forces")
    ).require_feasible()
    dev_peak = plan.peak_bytes["device"]
    assert dev_peak > 0
    assert plan.peak_bytes["host"] > 0

    # Device budget below required peak fails closed with MemoryError before GPU solve.
    short_dev = gqc.Calculator(
        method,
        device="cuda",
        basis=basis,
        resource_budget=ResourceBudget(device_bytes=dev_peak - 1),
    )
    with pytest.raises(MemoryError):
        short_dev.singlepoint(cell, kpoints=use_kpts, properties=("energy", "forces"))

    # Per-device budget below peak also fails closed.
    short_per_dev = gqc.Calculator(
        method,
        device="cuda",
        basis=basis,
        resource_budget=ResourceBudget(per_device_bytes=((0, dev_peak - 1),)),
    )
    with pytest.raises(MemoryError):
        short_per_dev.singlepoint(
            cell, kpoints=use_kpts, properties=("energy", "forces")
        )

    # Feasible host + device budget executes cleanly on CUDA.
    ok_cuda = gqc.Calculator(
        method,
        device="cuda",
        basis=basis,
        resource_budget=ResourceBudget(
            host_bytes=plan.peak_bytes["host"],
            device_bytes=dev_peak,
        ),
    )
    res_ok = ok_cuda.singlepoint(
        cell, kpoints=use_kpts, properties=("energy", "forces")
    )
    res_ref = probe.singlepoint(cell, kpoints=use_kpts, properties=("energy", "forces"))
    assert res_ok.converged
    assert res_ok.executed_backend == "cuda"
    assert np.isclose(res_ok.energy, res_ref.energy, atol=1e-11)
    assert res_ok.forces is not None and res_ref.forces is not None
    assert np.allclose(res_ok.forces, res_ref.forces, atol=1e-10)


def test_periodic_resource_hardening_batches_gamma_rsgdf_and_typed_oom() -> None:
    """Verify budgeted periodic GFN2 PreparedBatch, exact RS-GDF/complex-Gamma accounting, and typed OOM."""
    import json

    cell = _h2_cell()
    cell2 = Cell(
        atoms=(Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.5))),
        lattice=((6.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, 0.0, 6.0)),
    )

    # 1. Budgeted periodic gfn2-xtb PreparedBatch routes through periodic resource planning.
    probe_gfn2 = gqc.Calculator("gfn2-xtb", device="cpu")
    batch_plan = probe_gfn2.estimate_resources(
        [cell, cell2], properties=("energy", "forces")
    ).require_feasible()
    host_peak = batch_plan.peak_bytes["host"]
    with pytest.raises(MemoryError):
        gqc.Calculator(
            "gfn2-xtb",
            device="cpu",
            resource_budget=ResourceBudget(host_bytes=host_peak - 1),
        ).prepare_batch([cell, cell2])
    with gqc.Calculator(
        "gfn2-xtb",
        device="cpu",
        resource_budget=ResourceBudget(host_bytes=host_peak),
    ).prepare_batch([cell, cell2]) as batch:
        batch_res = batch.execute(properties=("energy", "forces"))
        assert len(batch_res.items) == 2
        assert all(
            item.succeeded and item.converged and item.forces is not None
            for item in batch_res.items
        )

    # 2. Gamma RS-GDF estimate matches native 24*naux^2 + 8*naux*nbf*(nbf+1).
    calc_pbe = gqc.Calculator("pbe-rks", basis="sto-3g", device="cpu")
    pbe_plan = calc_pbe.estimate_resources(cell).require_feasible()
    topo = json.loads(pbe_plan.requests[0].identity.topology)
    nbf, naux = int(topo["max_nbf"]), int(topo["max_naux"])
    expected_rsgdf = 24 * naux * naux + 8 * naux * nbf * (nbf + 1)
    est_map = {e.name: e.bytes for e in pbe_plan.requests[0].candidates[0].estimates}
    assert est_map["periodic_dft_rsgdf_tensors"] == expected_rsgdf

    # 3. Gamma UKS, HSE06, and Program (LDA) route through complex path (scalar_bytes=16).
    for complex_method in ("pbe-uks", "hse06-rks", "lda-rks"):
        c_plan = gqc.Calculator(
            complex_method, basis="sto-3g", device="cpu"
        ).estimate_resources(cell)
        c_est = {e.name: e.bytes for e in c_plan.requests[0].candidates[0].estimates}
        assert (
            c_est["periodic_dft_one_electron"]
            == 2 * est_map["periodic_dft_one_electron"]
        )

    # 4. Native DF memory budget violation raises typed OUT_OF_MEMORY (status 7), not INTERNAL_ERROR (8).
    with pytest.raises(RuntimeError, match=r"GENERATIVEQC error 7:") as exc_info:
        gqc.Calculator(
            "pbe-rks",
            basis="sto-3g",
            device="cpu",
            density_fitting_memory_budget_bytes=1,
        ).singlepoint(cell)
    assert "memory budget" in str(exc_info.value).lower()

    # 5. Extreme finite explicit k-points (e.g. +/-1e308) do not overflow HSE06 q-difference estimation.
    extreme_kpts = KPointSampling.explicit(((1.0e308, 0.0, 0.0), (-1.0e308, 0.0, 0.0)))
    hse_plan = gqc.Calculator(
        "hse06-rks", basis="sto-3g", device="cpu"
    ).estimate_resources(cell, kpoints=extreme_kpts)
    hse_plan.require_feasible()

    # 6. Periodic GFN2 batch resource estimation scales retained state across cells, and stress replay
    #    on a batch budgeted only for energy+forces is rejected before native stress execution.
    p1 = probe_gfn2.estimate_resources(
        [cell], properties=("energy", "forces")
    ).require_feasible()
    p2 = probe_gfn2.estimate_resources(
        [cell, cell], properties=("energy", "forces")
    ).require_feasible()
    assert p2.peak_bytes["host"] > p1.peak_bytes["host"]
    with gqc.Calculator(
        "gfn2-xtb",
        device="cpu",
        resource_budget=ResourceBudget(host_bytes=p2.peak_bytes["host"]),
    ).prepare_batch([cell, cell]) as batch:
        res_ef = batch.execute(properties=("energy", "forces"))
        assert len(res_ef.items) == 2
        with pytest.raises(MemoryError):
            batch.execute(properties=("energy", "forces", "stress"))
