"""Generate native CPU/CUDA GFN1 scalar & halogen triplet math from TensorIR (#837)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "python"))

import generativeqc_compiler  # noqa: F401
from generative_compiler.tensor.ad_program import linearize
from generative_compiler.tensor.optimize import prepare_for_backend
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.scalar_cpp import emit_scalar_cpp
from generativeqc_compiler.geometry.gfn1_runtime import (
    GFN1_RUNTIME_HALOGEN_VERSION,
    GFN1_RUNTIME_PAIR_VERSION,
    build_gfn1_runtime_halogen_primal,
    build_gfn1_runtime_halogen_vjp,
    build_gfn1_runtime_pair_kernel,
    build_gfn1_runtime_pair_primal,
)
from generativeqc_compiler.method.gfn1_es3 import (
    GFN1_ES3_VERSION,
    build_gfn1_es3_kernel,
    build_gfn1_es3_primal,
)

COORDINATION_INPUT_ORDER = ("distance", "radius", "d_distance")
COORDINATION_OUTPUT_ORDER = (
    "coordination",
    "coordination_distance_derivative",
)
REPULSION_INPUT_ORDER = (
    "distance",
    "pair_alpha",
    "pair_charge",
    "d_distance",
)
REPULSION_OUTPUT_ORDER = (
    "repulsion_energy",
    "repulsion_distance_derivative",
)
HALOGEN_INPUT_ORDER = (
    "ax",
    "ay",
    "az",
    "bx",
    "by",
    "bz",
    "cx",
    "cy",
    "cz",
    "strength",
    "scaled_radius",
)
HALOGEN_VJP_INPUT_ORDER = (*HALOGEN_INPUT_ORDER, "bar_energy")
HALOGEN_VJP_OUTPUT_ORDER = (
    "bar_ax",
    "bar_ay",
    "bar_az",
    "bar_bx",
    "bar_by",
    "bar_bz",
    "bar_cx",
    "bar_cy",
    "bar_cz",
)
ES3_INPUT_ORDER = ("gamma3", "charge")


def _subprogram(parent: Program, names: tuple[str, ...], kind: str) -> Program:
    return Program(
        {name: parent.outputs[name] for name in names},
        parent.nodes,
        provenance={"kind": kind, "parent_logical_hash": parent.logical_hash},
    )


def _host_device(source: str, function_name: str) -> str:
    source = source.replace(
        f"inline bool {function_name}(",
        f"GENERATIVEQC_GFN1_HD inline bool {function_name}(",
        1,
    )
    return source.replace("std::isfinite(", "gfn1_isfinite(")


def native_header() -> str:
    pair_primal = build_gfn1_runtime_pair_primal()
    pair_jvp = linearize(
        pair_primal,
        ("distance",),
        outputs=("coordination", "repulsion_energy"),
    )
    pair_kernel = build_gfn1_runtime_pair_kernel()
    coordination = prepare_for_backend(
        _subprogram(
            pair_kernel,
            COORDINATION_OUTPUT_ORDER,
            "gfn1-runtime-coordination-pair",
        ),
        backend="portable",
    )
    repulsion = prepare_for_backend(
        _subprogram(pair_kernel, REPULSION_OUTPUT_ORDER, "gfn1-runtime-repulsion-pair"),
        backend="portable",
    )

    halogen_primal = prepare_for_backend(
        build_gfn1_runtime_halogen_primal(), backend="portable"
    )
    halogen_vjp = prepare_for_backend(
        build_gfn1_runtime_halogen_vjp(), backend="portable"
    )

    es3_primal = build_gfn1_es3_primal()
    es3_kernel = build_gfn1_es3_kernel()
    es3_jvp = linearize(es3_primal, ("charge",), outputs=("energy",))
    es3_potential = _subprogram(
        es3_primal, ("potential",), "gfn1-es3-runtime-potential"
    )
    es3_energy = _subprogram(es3_primal, ("energy",), "gfn1-es3-runtime-energy")

    coordination_body = _host_device(
        emit_scalar_cpp(
            coordination,
            function_name="gfn1_coordination_pair_tensor",
            input_order=COORDINATION_INPUT_ORDER,
            output_order=COORDINATION_OUTPUT_ORDER,
            direct_scaled_bilinear=True,
            check_intermediates=False,
        ),
        "gfn1_coordination_pair_tensor",
    )
    repulsion_body = _host_device(
        emit_scalar_cpp(
            repulsion,
            function_name="gfn1_repulsion_pair_tensor",
            input_order=REPULSION_INPUT_ORDER,
            output_order=REPULSION_OUTPUT_ORDER,
            direct_scaled_bilinear=True,
            check_intermediates=False,
        ),
        "gfn1_repulsion_pair_tensor",
    )
    halogen_energy_body = _host_device(
        emit_scalar_cpp(
            halogen_primal,
            function_name="gfn1_halogen_triplet_energy_tensor",
            input_order=HALOGEN_INPUT_ORDER,
            output_order=("energy",),
            direct_scaled_bilinear=True,
            check_intermediates=False,
        ),
        "gfn1_halogen_triplet_energy_tensor",
    )
    halogen_vjp_body = _host_device(
        emit_scalar_cpp(
            halogen_vjp,
            function_name="gfn1_halogen_triplet_vjp_tensor",
            input_order=HALOGEN_VJP_INPUT_ORDER,
            output_order=HALOGEN_VJP_OUTPUT_ORDER,
            direct_scaled_bilinear=True,
            check_intermediates=False,
        ),
        "gfn1_halogen_triplet_vjp_tensor",
    )
    es3_potential_body = _host_device(
        emit_scalar_cpp(
            es3_potential,
            function_name="gfn1_es3_potential_tensor",
            input_order=ES3_INPUT_ORDER,
            output_order=("potential",),
        ),
        "gfn1_es3_potential_tensor",
    )
    es3_energy_body = _host_device(
        emit_scalar_cpp(
            es3_energy,
            function_name="gfn1_es3_energy_tensor",
            input_order=ES3_INPUT_ORDER,
            output_order=("energy",),
        ),
        "gfn1_es3_energy_tensor",
    )

    return f"""// Generated by tools/generate_gfn1_native.py from TensorIR; do not edit.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__CUDACC__)
#define GENERATIVEQC_GFN1_HD __host__ __device__
#else
#define GENERATIVEQC_GFN1_HD
#endif

namespace generativeqc::xtb::generated {{

inline constexpr const char* gfn1_pair_runtime_version =
    "{GFN1_RUNTIME_PAIR_VERSION}";
inline constexpr const char* gfn1_pair_primal_logical_hash =
    "{pair_primal.logical_hash}";
inline constexpr const char* gfn1_pair_distance_jvp_hash =
    "{pair_jvp.derivative_hash}";
inline constexpr const char* gfn1_pair_kernel_logical_hash =
    "{pair_kernel.logical_hash}";
inline constexpr const char* gfn1_halogen_runtime_version =
    "{GFN1_RUNTIME_HALOGEN_VERSION}";
inline constexpr const char* gfn1_halogen_primal_logical_hash =
    "{halogen_primal.logical_hash}";
inline constexpr const char* gfn1_halogen_vjp_logical_hash =
    "{halogen_vjp.logical_hash}";
inline constexpr const char* gfn1_es3_runtime_version =
    "{GFN1_ES3_VERSION}";
inline constexpr const char* gfn1_es3_primal_logical_hash =
    "{es3_primal.logical_hash}";
inline constexpr const char* gfn1_es3_charge_jvp_hash =
    "{es3_jvp.derivative_hash}";
inline constexpr const char* gfn1_es3_kernel_logical_hash =
    "{es3_kernel.logical_hash}";

GENERATIVEQC_GFN1_HD inline bool gfn1_isfinite(double value) noexcept {{
#if defined(__CUDA_ARCH__)
  return isfinite(value);
#else
  return std::isfinite(value);
#endif
}}

struct Gfn1CoordinationPairResult {{
  double value = 0.0;
  double distance_derivative = 0.0;
}};

struct Gfn1RepulsionPairResult {{
  double energy = 0.0;
  double distance_derivative = 0.0;
}};

struct Gfn1HalogenTripletResult {{
  double energy = 0.0;
  double ga[3] = {{0.0, 0.0, 0.0}};
  double gb[3] = {{0.0, 0.0, 0.0}};
  double gc[3] = {{0.0, 0.0, 0.0}};
}};

{coordination_body}
{repulsion_body}
{halogen_energy_body}
{halogen_vjp_body}
{es3_potential_body}
{es3_energy_body}
GENERATIVEQC_GFN1_HD inline bool evaluate_gfn1_coordination_pair(
    double distance, double radius, Gfn1CoordinationPairResult& result) noexcept {{
  return gfn1_coordination_pair_tensor(
      distance, radius, 1.0, result.value, result.distance_derivative);
}}

GENERATIVEQC_GFN1_HD inline bool evaluate_gfn1_repulsion_pair(
    double distance, double pair_alpha, double pair_charge,
    Gfn1RepulsionPairResult& result) noexcept {{
  return gfn1_repulsion_pair_tensor(
      distance, pair_alpha, pair_charge, 1.0,
      result.energy, result.distance_derivative);
}}

GENERATIVEQC_GFN1_HD inline bool evaluate_gfn1_halogen_triplet(
    double ax, double ay, double az, double bx, double by, double bz,
    double cx, double cy, double cz, double strength, double scaled_radius,
    bool compute_gradient, Gfn1HalogenTripletResult& result) noexcept {{
  result = {{}};
  if (!gfn1_halogen_triplet_energy_tensor(
          ax, ay, az, bx, by, bz, cx, cy, cz, strength, scaled_radius,
          result.energy)) {{
    return false;
  }}
  if (!compute_gradient) {{
    return true;
  }}
  return gfn1_halogen_triplet_vjp_tensor(
      ax, ay, az, bx, by, bz, cx, cy, cz, strength, scaled_radius, 1.0,
      result.ga[0], result.ga[1], result.ga[2],
      result.gb[0], result.gb[1], result.gb[2],
      result.gc[0], result.gc[1], result.gc[2]);
}}

GENERATIVEQC_GFN1_HD inline bool evaluate_gfn1_es3_potential(
    double gamma3, double atomic_charge, double* result) noexcept {{
  if (result == nullptr || !gfn1_isfinite(gamma3) || !gfn1_isfinite(atomic_charge)) {{
    return false;
  }}
  if (atomic_charge == 0.0 || gamma3 == 0.0) {{
    *result = 0.0;
    return true;
  }}
  return gfn1_es3_potential_tensor(gamma3, atomic_charge, *result) &&
         gfn1_isfinite(*result);
}}

GENERATIVEQC_GFN1_HD inline bool evaluate_gfn1_es3_energy(
    double gamma3, double atomic_charge, double* result) noexcept {{
  if (result == nullptr || !gfn1_isfinite(gamma3) || !gfn1_isfinite(atomic_charge)) {{
    return false;
  }}
  if (atomic_charge == 0.0 || gamma3 == 0.0) {{
    *result = 0.0;
    return true;
  }}
  return gfn1_es3_energy_tensor(gamma3, atomic_charge, *result) &&
         gfn1_isfinite(*result);
}}

}}  // namespace generativeqc::xtb::generated

#undef GENERATIVEQC_GFN1_HD
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(native_header(), encoding="utf-8")


if __name__ == "__main__":
    main()
