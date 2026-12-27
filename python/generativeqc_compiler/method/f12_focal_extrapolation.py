"""Componentwise F12 focal-point basis-set extrapolation and AOT combination (#3206).

Implements the exact two-point linear extrapolation weights shared by energies
and analytic nuclear gradients:
- HF + CABS exponential law ``E(n) = E_inf + A exp(-alpha n)`` (default
  ``alpha = 1.63``, Karton-Martin / Hill-Peterson F12 convention).
- Correlation power law ``E(n) = E_inf + B n^{-p}`` (default ``p = 3.0`` for
  MP2-F12 / CCSD-F12b / (T), Helgaker et al.).
- Richardson 4-point central finite-difference gradient estimator and same-root
  subspace/CABS-rank admission guard for displaced-geometry checks.
- TensorIR + dynamic-dimension CPU/BLAS & CUDA/cuBLAS AOT linear component
  combiner so energies and analytic nuclear forces share identical weights
  with zero runtime JIT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    input_tensor,
)
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)

DEFAULT_HF_CABS_EXPONENT = 1.63
DEFAULT_CORRELATION_POWER = 3.0

_REP_COMPONENTS = 5
_REP_COORDS = 9


@dataclass(frozen=True)
class TwoPointWeights:
    """Linear extrapolation weights ``w_low, w_high`` satisfying ``w_low + w_high == 1``."""

    cardinal_low: int
    cardinal_high: int
    weight_low: float
    weight_high: float
    law: str
    parameter: float

    def combine(self, value_low: float, value_high: float) -> float:
        """Apply linear extrapolation weights to scalar energies or force components."""
        return self.weight_low * value_low + self.weight_high * value_high


def exponential_extrapolation_weights(
    cardinal_low: int,
    cardinal_high: int,
    *,
    exponent: float = DEFAULT_HF_CABS_EXPONENT,
) -> TwoPointWeights:
    """Exact linear weights for ``E(n) = E_inf + A exp(-exponent * n)``.

    For ``n1 < n2``, eliminating ``A`` gives
    ``w_high = 1 / (1 - exp(-exponent * (n2 - n1)))`` and ``w_low = 1 - w_high``.
    """
    if (
        type(cardinal_low) is not int
        or type(cardinal_high) is not int
        or not 0 < cardinal_low < cardinal_high
    ):
        raise ValueError("extrapolation requires integer cardinals 0 < n_low < n_high")
    if not math.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("exponential extrapolation requires finite exponent > 0")
    ratio = math.exp(-exponent * (cardinal_high - cardinal_low))
    denom = 1.0 - ratio
    if denom <= 0.0 or not math.isfinite(denom):
        raise ArithmeticError("degenerate exponential extrapolation denominator")
    w_high = 1.0 / denom
    w_low = -ratio / denom
    return TwoPointWeights(
        cardinal_low=cardinal_low,
        cardinal_high=cardinal_high,
        weight_low=w_low,
        weight_high=w_high,
        law="exponential",
        parameter=float(exponent),
    )


def power_law_extrapolation_weights(
    cardinal_low: int,
    cardinal_high: int,
    *,
    power: float = DEFAULT_CORRELATION_POWER,
) -> TwoPointWeights:
    """Exact linear weights for ``E(n) = E_inf + B n^{-power}``.

    For ``n1 < n2``, ``w_high = n2^p / (n2^p - n1^p)`` and
    ``w_low = -n1^p / (n2^p - n1^p)``.
    """
    if (
        type(cardinal_low) is not int
        or type(cardinal_high) is not int
        or not 0 < cardinal_low < cardinal_high
    ):
        raise ValueError("extrapolation requires integer cardinals 0 < n_low < n_high")
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError("power-law extrapolation requires finite power > 0")
    r = (cardinal_low / cardinal_high) ** power
    denom = 1.0 - r
    if denom <= 0.0 or not math.isfinite(denom):
        raise ArithmeticError("degenerate power-law extrapolation denominator")
    w_high = 1.0 / denom
    w_low = -r / denom
    return TwoPointWeights(
        cardinal_low=cardinal_low,
        cardinal_high=cardinal_high,
        weight_low=w_low,
        weight_high=w_high,
        law="power_law",
        parameter=float(power),
    )


@dataclass(frozen=True)
class FocalComponentTerm:
    """One additive component term in an F12 focal-point composite recipe."""

    name: str
    basis: str
    weight: float


def plan_f12_focal_weights(
    *,
    hf_cabs: int | tuple[int, int],
    mp2_f12: int | tuple[int, int],
    cc_increment: int | tuple[int, int] | None = None,
    triples: int | tuple[int, int] | None = None,
    hf_exponent: float = DEFAULT_HF_CABS_EXPONENT,
    correlation_power: float = DEFAULT_CORRELATION_POWER,
    include_delta_cv: bool = False,
    include_delta_sr: bool = False,
) -> tuple[FocalComponentTerm, ...]:
    """Expand a componentwise F12 focal recipe into signed linear basis weights.

    Energies and analytic nuclear forces use the exact same returned linear
    weights. ``cc_increment`` represents ``E(CCSD-F12b) - E(MP2-F12)`` evaluated
    at one matched basis and correlated space per term.
    """
    terms: list[FocalComponentTerm] = []

    def add_component(
        name: str, spec: int | tuple[int, int], *, exponential: bool
    ) -> None:
        if type(spec) is int:
            if spec <= 0:
                raise ValueError(f"{name} cardinal number must be positive")
            terms.append(FocalComponentTerm(name, f"X={spec}", 1.0))
            return
        if not isinstance(spec, tuple) or len(spec) != 2:
            raise ValueError(f"{name} requires an int cardinal or (low, high) pair")
        w = (
            exponential_extrapolation_weights(spec[0], spec[1], exponent=hf_exponent)
            if exponential
            else power_law_extrapolation_weights(
                spec[0], spec[1], power=correlation_power
            )
        )
        terms.append(FocalComponentTerm(name, f"X={spec[0]}", w.weight_low))
        terms.append(FocalComponentTerm(name, f"X={spec[1]}", w.weight_high))

    add_component("hf_cabs", hf_cabs, exponential=True)
    add_component("mp2_f12_corr", mp2_f12, exponential=False)
    if cc_increment is not None:
        add_component("ccsd_f12b_minus_mp2_f12", cc_increment, exponential=False)
    if triples is not None:
        add_component("triples", triples, exponential=False)
    if include_delta_cv:
        terms.append(FocalComponentTerm("delta_cv", "cv_minus_val", 1.0))
    if include_delta_sr:
        terms.append(FocalComponentTerm("delta_sr", "x2c1e_minus_nr", 1.0))
    return tuple(terms)


def richardson_central_force(
    e_plus_h: float,
    e_minus_h: float,
    e_plus_2h: float,
    e_minus_2h: float,
    step: float,
) -> float:
    """Fourth-order Richardson force ``-dE/dR`` from four same-root displacements.

    Combines central differences at ``h`` and ``2h``:
    ``F = -(4 D(h) - D(2h)) / 3 = -(8(E(+h) - E(-h)) - (E(+2h) - E(-2h))) / (12 h)``.
    """
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("displacement step must be finite and positive")
    if not all(map(math.isfinite, (e_plus_h, e_minus_h, e_plus_2h, e_minus_2h))):
        raise ValueError("displaced energies must be finite")
    d1 = (e_plus_h - e_minus_h) / (2.0 * step)
    d2 = (e_plus_2h - e_minus_2h) / (4.0 * step)
    return -(4.0 * d1 - d2) / 3.0


def verify_same_root_displacement(
    reference_cabs_rank: int,
    displaced_cabs_rank: int,
    min_occupied_singular_value: float,
    *,
    overlap_threshold: float = 0.99,
) -> None:
    """Reject displaced geometries that changed CABS rank or electronic root."""
    if reference_cabs_rank != displaced_cabs_rank:
        raise ValueError(
            f"CABS rank changed across displacement ({reference_cabs_rank} -> {displaced_cabs_rank})"
        )
    if (
        not math.isfinite(min_occupied_singular_value)
        or min_occupied_singular_value < overlap_threshold
    ):
        raise ValueError(
            f"occupied subspace overlap {min_occupied_singular_value:.6f} below same-root threshold {overlap_threshold}"
        )


def build_focal_linear_combine_program(n_components: int, n_coords: int) -> Program:
    """TensorIR linear combiner applying identical weights to energies and forces."""
    if any(type(n) is not int or n < 1 for n in (n_components, n_coords)):
        raise ValueError("positive component and coordinate counts required")
    comp = Index("k", IndexSpace("focal_components", "component", n_components))
    coord = Index("x", IndexSpace("nuclear_coordinates", "cartesian", n_coords))
    weights = input_tensor("weights", TensorSpec((comp,), role="input"))
    energies = input_tensor("component_energies", TensorSpec((comp,), role="input"))
    forces = input_tensor("component_forces", TensorSpec((comp, coord), role="input"))
    return Program(
        {
            "total_energy": einsum("k,k->", weights, energies),
            "total_force": einsum("k,kx->x", weights, forces),
        },
        provenance={
            "method": "componentwise F12 focal-point linear energy and force combination"
        },
    )


def _focal_combine_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_components", "n_coords"),
        simple_spaces={
            "focal_components": "n_components",
            "nuclear_coordinates": "n_coords",
        },
    )


def emit_focal_linear_combine_aot_cpu(
    *, namespace: str = "generativeqc::method::f12_focal_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT kernel for focal energy & force combination."""
    prog = prepare_runtime_program(
        build_focal_linear_combine_program(_REP_COMPONENTS, _REP_COORDS), backend="cpu"
    )
    return emit_runtime_aot_cpu(
        (RuntimeAotFunction("f12_focal_combine", prog),),
        _focal_combine_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.method.f12_focal_extrapolation; do not edit.",
    )


def emit_focal_linear_combine_aot_cuda(
    *, namespace: str = "generativeqc::method::f12_focal_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT kernel for focal energy & force combination."""
    prog = prepare_runtime_program(
        build_focal_linear_combine_program(_REP_COMPONENTS, _REP_COORDS), backend="cuda"
    )
    return emit_runtime_aot_cuda(
        (RuntimeAotFunction("f12_focal_combine", prog),),
        _focal_combine_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.method.f12_focal_extrapolation; do not edit.",
    )
