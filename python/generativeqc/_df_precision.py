"""Application-budget admission for the complete fitted stationary consumer.

SCF proposals and semilocal geometry have separate qualification identities.
The fitted integral, metric and integral-response producers remain strict.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from . import _native
from .force_aware_numerics import TargetErrorBudget
from .profiles import canonical_hash


def fitted_scf_budget_admitted(calculator: Any, budget: Any) -> bool:
    """Recognize the separate strict-J/mixed-XC proposal capability.

    This constructor-level gate authenticates the complete local model, stock
    grid, transport and budget. Native preparation additionally checks actual
    basis dimensions, angular momenta, resources and the final physical state.
    It grants no mixed DF-integral or mixed-gradient capability.
    """
    from .ks import GridSpec

    options = getattr(calculator, "_ks_options", None)
    capability = getattr(
        getattr(calculator, "_library", None),
        "generativeqc_application_df_xc_precision_version_v1",
        None,
    )
    if (
        capability is None
        or capability() != 1
        or getattr(calculator, "_device_name", None) != "cuda"
        or getattr(calculator, "_density_fitting_mode", None)
        not in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
        or not isinstance(budget, TargetErrorBudget)
        or budget.energy_abs < 1e-5
        or budget.force_max_abs < 1e-4
        or (budget.force_rms is not None and budget.force_rms < 3e-5)
        or options is None
        or options.xc_schedule != "device_fused"
        or getattr(options, "_method_ir", None) is None
    ):
        return False
    qualification = _qualified_models().get(options.method_ir.identity)
    if qualification == "gqc-rxn-3c-df-rks-budget-fp32-v1":
        return options.grid in (GridSpec.treutler(level=2), GridSpec.treutler(level=3))
    return options.grid == GridSpec.treutler(level=3) and qualification in (
        "pbe-df-rks-budget-fp32-v1",
        "r2scan-df-rks-budget-fp32-v1",
    )


DF_GRADIENT_QUALIFICATIONS = frozenset(
    f"{name}-df-rks{domain}-budget-fp32-v1"
    for domain in ("", "-treutler")
    for name in ("pbe", "pbe0", "b3lyp", "r2scan", "m06-2x", "gqc-rxn-3c")
) | frozenset(
    f"{name}-df-rks-treutler-xc-budget-fp32-v1"
    for name in ("pbe", "r2scan", "gqc-rxn-3c")
)


@lru_cache(maxsize=1)
def _qualified_models() -> dict[str, str]:
    from generativeqc_compiler.method import resolve_method

    models = {
        resolve_method(name, spin="unpolarized").identity: (
            f"{name.lower()}-df-rks-budget-fp32-v1"
        )
        for name in ("PBE", "PBE0", "B3LYP", "R2SCAN", "M06-2X")
    }
    models[resolve_method("GQC-RXN-3C-ELEC", spin="unpolarized").identity] = (
        "gqc-rxn-3c-df-rks-budget-fp32-v1"
    )
    return models


def fitted_gradient_admission(calculator: Any, state: Any, basis: Any) -> str | None:
    """Select a bounded complete model, never a point-code/name-only ingredient.

    Called with the validated native state used by the stationary consumer.
    Missing optional provider evidence denies selection; stale evidence remains
    an error. Geometry and final-state validation still belong to the consumer.
    The constructor binds the canonical 3c basis; the facade additionally checks
    both typed correction results before publishing a complete 3c qualification.
    """
    from ._ks_snapshot import NativeKsSnapshot
    from .ks import GridSpec

    budget = getattr(calculator, "_application_precision_budget", None)
    if not isinstance(budget, TargetErrorBudget) or (
        budget.energy_abs < 1e-6
        or budget.force_max_abs < 1e-5
        or (budget.force_rms is not None and budget.force_rms < 3e-6)
    ):
        return None
    source = state._source
    if type(source) is not NativeKsSnapshot:
        return None
    qualification = _qualified_models().get(source.method_ir.identity)
    if qualification is None:
        return None
    default_grid = source.grid_spec == GridSpec.treutler(level=3) or (
        qualification == "gqc-rxn-3c-df-rks-budget-fp32-v1"
        and source.grid_spec == GridSpec.treutler(level=2)
    )
    strict_scf = (
        calculator._precision_mode == _native.PRECISION_FP64
        and calculator._energy_tolerance <= 1e-10
        and calculator._density_tolerance <= 1e-8
        and calculator._screening_tolerance <= 1e-12
    )
    # A budget-converged state has its own combined endpoint qualification.
    # Require the live native snapshot's authenticated force allowance; neither
    # a model label nor a caller's relaxed density tolerance grants this path.
    budget_scf = (
        default_grid
        and fitted_scf_budget_admitted(calculator, budget)
        and calculator._precision_mode == _native.PRECISION_AUTO
        and calculator._energy_tolerance <= 1e-6
        and calculator._density_tolerance <= 1e-4
        and calculator._screening_tolerance <= 1e-10
        and 0 < getattr(source, "stationarity_tolerance", 0) <= 1e-4
    )
    # Default Treutler grids have separate complete-model qualification. Keep
    # legacy tensor-grid limits distinct; a new grid label never widens those.
    # Below 96 AOs, complete default-grid endpoints do not reliably amortize
    # conversion/setup costs. This profitability floor is not a numerical gate.
    qualified_shape = (
        96 <= basis.nao <= 1200 and 2 <= basis.natom <= 96
        if default_grid
        else 24 <= basis.nao <= 96 and 2 <= basis.natom <= 12
    )
    if (
        source.backend != "cuda"
        or source.hamiltonian != "all-electron"
        or state.identity.spin != "unpolarized"
        or not (strict_scf or budget_scf)
        or calculator._density_fitting_mode
        not in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
        or not qualified_shape
        or any(shell.angular_momentum > 2 for shell in basis.shells)
        or (
            not default_grid
            and source.grid_spec not in (GridSpec(24, 8, 16), GridSpec(48, 16, 32))
        )
    ):
        return None
    correction_model = calculator._dispersion_method_ir
    if correction_model is not None:
        from generativeqc_compiler.method import resolve_method

        valid_composite = (
            qualification == "r2scan-df-rks-budget-fp32-v1"
            and correction_model.identity
            == resolve_method("R2SCAN-3c", spin="unpolarized").identity
        ) or (
            qualification == "gqc-rxn-3c-df-rks-budget-fp32-v1"
            and correction_model.identity
            == resolve_method("GQC-RXN-3C", spin="unpolarized").identity
        )
        if not valid_composite:
            return None
    try:
        coulomb, exchange, threshold = source.fock_provider_proof()
    except NotImplementedError:
        return None
    expected_exchange = "density-fitted" if source.coefficients[2] else None
    if (coulomb, exchange, threshold) != (
        "density-fitted",
        expected_exchange,
        1e-10,
    ):
        return None
    if budget_scf:
        return qualification.replace("-df-rks-budget-", "-df-rks-treutler-xc-budget-")
    return (
        qualification.replace("-df-rks-", "-df-rks-treutler-")
        if default_grid
        else qualification
    )


def fitted_gradient_precision(qualification: str, result: Any) -> dict:
    """Publish completed consumer work without inventing native SCF counters.

    Candidate points count actual enqueues. Guarded XC tails may use FP64;
    they are not a census of interior point-graph arithmetic. A numerical retry
    keeps rejected work separate from the strictly returned gradient.
    """
    if qualification not in DF_GRADIENT_QUALIFICATIONS:
        raise ValueError("unqualified fitted gradient model")
    work = result.work
    points = work.get("fp32_geometry_points", 0)
    rejected = work.get("rejected_semilocal_work", {})
    attempts = points + rejected.get("fp32_geometry_points", 0)
    retries = work.get("fp64_geometry_retries", 0)
    if (
        retries not in (0, 1)
        or (retries and (points or not attempts))
        or work.get("xc_points", 0) <= 0
        or work.get("grid_density_source") != "exact-final-scf-device-binding"
        or work.get("native_integral_resources", {}).get("density_fitted_provider") != 1
        or (points and points != work["xc_points"])
    ):
        raise RuntimeError("fitted gradient precision lacks complete producer work")
    return {
        "schema_version": 4,
        "owner": "python-stationary-cuda",
        "complete": True,
        "qualification": qualification,
        "state_identity": canonical_hash(result.state_identity.to_payload()),
        "plan_identity": result.plan_identity,
        "returned_mode": "mixed" if points else "fp64",
        "attempted_fp32_geometry_points": attempts,
        "returned_fp32_geometry_points": points,
        "attempted_fp32_geometry_batches": work.get("fp32_geometry_batches", 0)
        + rejected.get("fp32_geometry_batches", 0),
        "attempted_fp32_grid_points": 0,
        "fp64_gradient_retries": retries,
        "capability_fallback": work.get("fp32_geometry_unavailable"),
        "point_count_scope": "enqueued-geometry; guarded-xc-tails-may-widen",
        "strict_components": (
            "scf",
            "ao-producer",
            "one-electron-and-overlap-pulay",
            "df-integrals-and-metric-response",
            "global-reductions",
        ),
    }
