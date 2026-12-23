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
