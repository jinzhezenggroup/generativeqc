"""Public CUDA KS work receipts preserve native counts across result adapters."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Calculator, _precision_work
from generativeqc._calculator_native import _CalculatorNativeMixin

STAGE_COUNTS = (
    "mixed_stage_fock_builds",
    "strict_stage_fock_builds",
    "post_scf_fock_builds",
)
WATER = [("O", (0, 0, 0)), ("H", (1.43, 0, 1.11)), ("H", (-1.43, 0, 1.11))]


@pytest.mark.parametrize(
    ("valid", "native_counts", "expected"),
    (
        (True, (0, 4, 2), (0, 4, 2)),
        (True, (2**64 - 1, 4, 0), (None, 4, 0)),
        (False, (0, 0, 0), (None, None, None)),
    ),
)
def test_cuda_ks_precision_counts_distinguish_zero_and_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    valid: bool,
    native_counts: tuple[int, int, int],
    expected: tuple[int | None, int | None, int | None],
) -> None:
    native = dict(zip(STAGE_COUNTS, native_counts, strict=True))
    native["operator_work_counters_valid"] = valid
    calc = SimpleNamespace(
        _device_name="cuda",
        _ks_options=object(),
        _library=object(),
        _precision_provenance=lambda *_: dict(native),
    )
    monkeypatch.setattr(
        _precision_work, "query_precision_work", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        _precision_work, "query_gradient_precision", lambda *args, **kwargs: None
    )
    receipt = _CalculatorNativeMixin._precision_report(calc, None)
    assert tuple(receipt[name] for name in STAGE_COUNTS) == expected


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires explicit CUDA KS qualification",
)
@pytest.mark.parametrize(
    ("method", "multiplicity", "fitting", "precision"),
    (
        ("pbe-rks", 1, "none", "fp64"),
        ("pbe-rks", 1, "cuda", "fp64"),
        ("pbe-uks", 2, "none", "fp64"),
        ("pbe-rks", 1, "none", "auto"),
    ),
)
@pytest.mark.parametrize("properties", [("energy",), ("energy", "forces")])
def test_cuda_ks_scalar_and_prepared_work_receipts(
    method: str,
    multiplicity: int,
    fitting: str,
    precision: str,
    properties: tuple[str, ...],
) -> None:
    geometry = WATER if multiplicity == 1 else WATER[:2]
    calculator = Calculator(
        method=method,
        device="cuda",
        basis="sto-3g",
        basis_representation="spherical",
        density_fitting=fitting,
        auxiliary_basis="sto-3g" if fitting == "cuda" else None,
        precision=precision,
    )

    result = calculator.singlepoint(
        geometry, multiplicity=multiplicity, properties=properties
    )
    with calculator.prepare_batch(
        [geometry], multiplicities=[multiplicity], warm_start=False
    ) as prepared:
        item = prepared.execute(properties=properties, strict=True).items[0]

    for output in (result, item):
        assert output.converged and output.executed_backend == "cuda"
        assert output.fock_builds == output.ks_diagnostic.fock_builds
        assert output.fock_builds > 0
        provenance = output.precision
        assert provenance["operator_work_counters_valid"]
        for key, kind in zip(
            STAGE_COUNTS, ("mixed_fock", "strict_fock", "post_scf_fock"), strict=True
        ):
            assert provenance[key] == sum(
                event["count"]
                for event in provenance["scf_fock_timeline"]
                if event["kind"] == kind
            )
    assert result.energy == pytest.approx(item.energy, abs=1e-8)
    if "forces" in properties:
        np.testing.assert_allclose(result.forces, item.forces, atol=5e-7, rtol=0)
