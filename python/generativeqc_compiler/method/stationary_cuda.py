"""CUDA lowering composition for the bounded stationary RKS diagnostic.

Primitive recurrences, Becke local AD and AO bilinear AD remain their existing
compiler programs; their bounded primitive/geometry contractions are emitted here.
Native code owns allocation, validation, transfers, launches and ABI only.
Generation is host-only and does not import the public runtime or probe CUDA.

Rationale: .agents/notes/implemented/architecture/2026-09-20-stationary-cuda-emitted-contractions.md
"""

import json
import os
import re
import typing
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from time import perf_counter

from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_runtime import CudaArtifact
from generativeqc_compiler.common.native_runtime import (
    compile_cuda_object,
    link_cuda_objects,
    replay_cuda_object,
    replay_linked_cuda_runtime,
)
from generativeqc_compiler.common.paths import asset_path, source_hashes
from generativeqc_compiler.common.provenance import canonical_hash, file_hash
from generativeqc_compiler.common.semantic_source_cache import cached_sources
from generativeqc_compiler.common.source_cache import cache_source
from generativeqc_compiler.method.stationary_resources import (
    BECKE_COOPERATIVE_CONTROL_BYTES,
    BECKE_COOPERATIVE_THREADS,
    BECKE_PAIR_TILE_ROWS,
    BECKE_RETAINED_MAX_ATOMS,
    GEOMETRY_MAX_LANES,
    GEOMETRY_MAX_SCRATCH_BYTES,
    GEOMETRY_THREADS,
)
from generativeqc_compiler.tensor.cuda_inline import exact_cuda_literal
from generativeqc_compiler.xc.automatic_semilocal import (
    automatic_functional_name,
    automatic_registry_entries,
    automatic_scf_domain,
)
from generativeqc_compiler.xc.geometry_cuda import emit_geometry_cuda
from generativeqc_compiler.xc.host_range_point import DOMAIN as RANGE_WORK_DOMAIN

from ._generated_stationary_aot_profiles import STATIONARY_AOT_BUILD_PROFILES
from .bulk_ks import automatic_method
from .dispersion import DispersionCorrectionPrimitive
from .host_range_point import points as range_points
from .spec import SemilocalXCPrimitive, resolve_method
from .stationary_becke_phased import emit_stationary_phased_becke_cuda
from .stationary_gradient import (
    COMPOSITE_STATIONARY_EXTERNAL_SOURCES,
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)
from .stationary_weight_lowering import _weight_expression

STATIONARY_RUNTIME_SOURCE_NAMES = (
    "one_electron",
    "coulomb",
    "xc_ao",
    "xc_grid",
    "xc_weight",
    "overlap_pulay",
    "nuclear",
)
_FUSED_WEIGHT_SOURCES = ("one_electron", "coulomb", "overlap_pulay")
_SPLIT_COMPILE_THREADS_ENV = "GENERATIVEQC_STATIONARY_CUDA_SPLIT_COMPILE_THREADS"


def stationary_runtime_sources(
    plan: StationaryGradientPlan, *, include_external: bool = False
) -> tuple[str, ...]:
    """Retain plan order for contributions owned by the bounded CUDA arena.

    ECP and range/nonlocal providers retain separate ownership. Full-range
    exchange uses the same ERI derivative provider as Coulomb, with its own
    same-spin density pairing and compiler-derived weight.
    """
    return tuple(
        source
        for source in plan.source_names
        if include_external
        or source in (*STATIONARY_RUNTIME_SOURCE_NAMES, "exact_exchange")
    )


_NATIVE_EXTERNAL_PROVIDER_SOURCES = frozenset(("ecp_local", "ecp_nonlocal"))

# One authority for the complete resident range/nonlocal consumer inventory.
# Admission still requires the native semilocal and Fock provider capabilities.
COMPOSITE_STATIONARY_CUDA_EXTERNAL_SOURCES = COMPOSITE_STATIONARY_EXTERNAL_SOURCES


def stationary_external_provider_sources(
    plan: StationaryGradientPlan,
) -> tuple[str, ...]:
    """Return plan sources intentionally owned outside the shared CUDA arena."""
    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError("stationary source inventory requires StationaryGradientPlan")
    return tuple(
        source
        for source in plan.external_source_names
        if source not in _NATIVE_EXTERNAL_PROVIDER_SOURCES
    )


def _runtime_layout_cuda(
    plan: StationaryGradientPlan, *, include_external: bool = False
) -> str:
    sources = stationary_runtime_sources(plan, include_external=include_external)
    integral_slots = [
        sources.index(s)
        for s in (*_FUSED_WEIGHT_SOURCES, "exact_exchange")
        if s in sources
    ]
    return "\n".join(
        (
            "namespace generativeqc_stationary_cuda {",
            f"constexpr unsigned stationary_source_count = {len(sources)};",
            f"constexpr size_t stationary_becke_retained_max_atoms = {BECKE_RETAINED_MAX_ATOMS};",
            f"constexpr size_t stationary_becke_pair_tile_rows = {BECKE_PAIR_TILE_ROWS};",
            f"constexpr size_t stationary_becke_threads = {BECKE_COOPERATIVE_THREADS};",
            f"constexpr size_t stationary_becke_control_bytes = {BECKE_COOPERATIVE_CONTROL_BYTES};",
            f"constexpr size_t stationary_geometry_max_lanes = {GEOMETRY_MAX_LANES};",
            f"constexpr size_t stationary_geometry_max_scratch_bytes = {GEOMETRY_MAX_SCRATCH_BYTES};",
            f"constexpr size_t stationary_geometry_max_threads = {GEOMETRY_THREADS};",
            f"constexpr unsigned stationary_nuclear_source = {sources.index('nuclear')};",
            f"constexpr unsigned stationary_xc_source = {sources.index('xc_ao')};",
            "__host__ __device__ inline bool stationary_integral_source(int64_t source) {",
            "  return "
            + " || ".join(f"source == {slot}" for slot in integral_slots)
            + ";",
            "}",
            "}",
            "",
        )
    )


def _split_compile_options(
    environment: typing.Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return explicit NVCC split-compilation flags for this oversized runtime."""

    env = os.environ if environment is None else environment
    raw = env.get(_SPLIT_COMPILE_THREADS_ENV, "1")
    try:
        threads = int(raw)
    except ValueError as error:
        raise ValueError(f"{_SPLIT_COMPILE_THREADS_ENV} must be an integer") from error
    if not 1 <= threads <= 32:
        raise ValueError(f"{_SPLIT_COMPILE_THREADS_ENV} must be in [1,32]")
    return () if threads == 1 else (f"--split-compile={threads}",)


def emit_stationary_weight_cuda(
    plan: typing.Any,
    *,
    include_plan_identity: bool = True,
    include_external: bool = False,
) -> str:
    """Emit pointwise device weights directly from StationaryGradientPlan TensorIR."""
    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError(
            "stationary CUDA weight lowering requires StationaryGradientPlan"
        )
    functions = [
        "namespace generativeqc_stationary_cuda {",
        *([f"// stationary-plan: {plan.identity}"] if include_plan_identity else []),
    ]
    dispatch: list[str] = []
    sources = stationary_runtime_sources(plan, include_external=include_external)
    for source in (
        *_FUSED_WEIGHT_SOURCES,
        *(("exact_exchange",) if plan.exchange is not None else ()),
    ):
        lowered, arity = _weight_expression(plan, source)
        symbol = f"stationary_weight_{source}"
        functions.extend(
            (
                f"// stationary-weight-program-{source}: {lowered.original_logical_hash}",
                f"// stationary-weight-specialization-{source}: {lowered.specialization_logical_hash}",
                f"// stationary-weight-lowered-{source}: {lowered.optimized_logical_hash}",
                f"// stationary-weight-optimizer-{source}: {lowered.optimizer_identity}",
                f"__device__ inline double {symbol}(const double* density, const double* weighted_density, size_t n, const int64_t* ao) {{",
                f"  return {lowered.expression};",
                "}",
            )
        )
        slot = sources.index(source)
        checks = " || ".join(
            f"ao[{i}] < 0 || ao[{i}] >= int64_t(n)" for i in range(arity)
        )
        dispatch.extend(
            (
                f"    case {slot}:",
                f"      if ({checks}) return false;",
                f"      value = {symbol}(density, weighted_density, n, ao);",
                "      return isfinite(value);",
            )
        )
    functions.extend(
        (
            "__device__ inline bool stationary_source_weight(unsigned source, const double* density, const double* weighted_density, size_t n, const int64_t* ao, double& value) {",
            "  switch (source) {",
            *dispatch,
            "    default: return false;",
            "  }",
            "}",
            "}  // namespace generativeqc_stationary_cuda",
            "",
        )
    )
    return "\n".join(functions)


_STATIONARY_SCIENTIFIC_KERNELS = r"""namespace generativeqc_stationary_cuda {
__global__ void task_kernel(
    const int64_t* tasks, const double* charges, size_t count, const double* primitives,
    size_t nprimitive, const int64_t* ao_ranges, const double* ao_norms,
    const int64_t* ao_atoms, const double* centers, const double* density,
    const double* weighted_density, size_t nao, size_t na, double* output, int* error) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
    const int64_t* task = tasks + task_stride * i;
    const auto kind = unsigned(task[0]);
    const auto source = task[1];
    const auto rank = task[2];
    const auto nucleus = task[3];
    if (!stationary_integral_source(source) || (rank != 2 && rank != 4) ||
        (nucleus >= 0 && (rank != 2 || nucleus >= int64_t(na)))) {
      atomicExch(error, 1);
      return;
    }
    double source_weight = 1.0;
    if (!stationary_source_weight(unsigned(source), density, weighted_density, nao,
                                  task + 4, source_weight) || !isfinite(charges[i])) {
      atomicExch(error, 1);
      return;
    }
    size_t starts[4]{}, counts[4]{};
    size_t primitive_work = 1;
    for (size_t center = 0; center < size_t(rank); ++center) {
      const auto ao = task[4 + center];
      if (ao < 0 || ao >= int64_t(nao)) {
        atomicExch(error, 1);
        return;
      }
      const auto begin = ao_ranges[2 * ao];
      const auto extent = ao_ranges[2 * ao + 1];
      if (begin < 0 || extent <= 0 || begin > int64_t(nprimitive) ||
          extent > int64_t(nprimitive) - begin) {
        atomicExch(error, 1);
        return;
      }
      starts[center] = size_t(begin);
      counts[center] = size_t(extent);
      primitive_work *= counts[center];
    }
    if (task[8] <= 0 || uint64_t(task[8]) != primitive_work) {
      atomicExch(error, 1);
      return;
    }
    double accumulated[12]{};
    for (size_t linear = 0; linear < primitive_work; ++linear) {
      double r[record_stride];
      for (size_t j = 0; j < record_stride; ++j) r[j] = 1.0;
      size_t cursor = linear;
      for (size_t center = size_t(rank); center-- > 0;) {
        const auto ao = task[4 + center];
        const size_t primitive = starts[center] + cursor % counts[center];
        cursor /= counts[center];
        const auto atom = ao_atoms[ao];
        if (atom < 0 || atom >= int64_t(na) || !isfinite(ao_norms[ao])) {
          atomicExch(error, 1);
          return;
        }
        r[center] = primitives[2 * primitive];
        r[16 + center] = primitives[2 * primitive + 1];
        r[20 + center] = ao_norms[ao];
        for (size_t k = 0; k < 3; ++k) r[4 + 3 * center + k] = centers[3 * atom + k];
      }
      if (nucleus >= 0)
        for (size_t k = 0; k < 3; ++k)
          r[4 + 3 * size_t(rank) + k] = centers[3 * size_t(nucleus) + k];
      r[25] = charges[i];
      double v[12]{};
      for (size_t j = 0; j < record_stride; ++j)
        if (!isfinite(r[j])) {
          atomicExch(error, 1);
          return;
        }
      for (size_t j = 0; j < 4; ++j)
        if (!(r[j] > 0)) {
          atomicExch(error, 1);
          return;
        }
      if (!first_derivative(kind, r, r + 4, v)) {
        atomicExch(error, 1);
        return;
      }
      double weight = source_weight * r[25];
      for (size_t j = 0; j < 4; ++j) weight *= r[16 + j] * r[20 + j];
      for (size_t j = 0; j < 12; ++j)
        accumulated[j] += finite(weight * v[j], error, 0);
    }
    for (size_t j = 0; j < 12; ++j)
      output[12 * i + j] = finite(accumulated[j], error, 0);
  }
}
__global__ void task_reduce(const double* input, const int64_t* tasks, size_t count,
                            const int64_t* ao_atoms, size_t na, double* output, int* error) {
  if (*error) return;
  const size_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= 3 * stationary_source_count * na) return;
  const size_t source = slot / (3 * na);
  if (!stationary_integral_source(int64_t(source))) return;
  const size_t coord = slot % (3 * na);
  double sum = 0;
  for (size_t i = 0; i < count; ++i) {
    const int64_t* task = tasks + task_stride * i;
    if (task[1] != int64_t(source)) continue;
    const size_t rank = size_t(task[2]);
    for (size_t center = 0; center < rank; ++center) {
      const auto atom = ao_atoms[task[4 + center]];
      if (atom == int64_t(coord / 3))
        sum += input[12 * i + 3 * center + coord % 3];
    }
    if (task[3] == int64_t(coord / 3))
      sum += input[12 * i + 3 * rank + coord % 3];
  }
  output[slot] = finite(output[slot] + sum, error, 0);
}
__device__ bool nuclear_pair(unsigned kind, int64_t a, int64_t b, double za, double zb,
                             const double* centers, size_t na, double* output, int* error) {
  if (a < 0 || b < 0 || a >= int64_t(na) || b >= int64_t(na) || a == b ||
      !isfinite(za) || !isfinite(zb) || !(za > 0) || !(zb > 0)) {
    atomicExch(error, 1);
    return false;
  }
  double r[record_stride];
  for (size_t j = 0; j < record_stride; ++j) r[j] = 1.0;
  r[0] = za;
  r[1] = zb;
  for (size_t k = 0; k < 3; ++k) {
    r[4 + k] = centers[3 * a + k];
    r[7 + k] = centers[3 * b + k];
  }
  double v[12]{};
  if (!first_derivative(kind, r, r + 4, v)) {
    atomicExch(error, 1);
    return false;
  }
  for (size_t k = 0; k < 3; ++k) {
    output[3 * stationary_nuclear_source * na + 3 * a + k] =
        finite(output[3 * stationary_nuclear_source * na + 3 * a + k] + v[k], error, 0);
    output[3 * stationary_nuclear_source * na + 3 * b + k] =
        finite(output[3 * stationary_nuclear_source * na + 3 * b + k] + v[3 + k], error, 0);
  }
  return !*error;
}
__global__ void nuclear_kernel(unsigned kind, int64_t a, int64_t b, double za, double zb,
                               const double* centers, size_t na, double* output, int* error) {
  nuclear_pair(kind, a, b, za, zb, centers, na, output, error);
}
__global__ void nuclear_all_kernel(unsigned kind, const double* charges, const double* centers,
                                   size_t na, double* output, int* error) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (size_t a = 0; a < na; ++a)
    for (size_t b = 0; b < a; ++b)
      if (!nuclear_pair(kind, int64_t(a), int64_t(b), charges[a], charges[b], centers, na, output,
                        error))
        return;
}
__global__ void validate_centers(const double* centers, size_t na, double tolerance,
                                generativeqc_grid_adjoint::CenterPair* center_pairs, int* error) {
  if (!generativeqc_grid_adjoint::prepare_center_geometry(
          centers, na, tolerance, center_pairs, local_norm, local_ratio_geometry))
    atomicExch(error, 1);
}
template <bool restricted_point = false, class Arithmetic = double>
__device__ bool geometry_point_setup(generativeqc::dft::GridTaskView view,
    size_t p, size_t owner, size_t na,
    const double* raw, const double* external, size_t external_stride, size_t external_offset,
    double* grad, StationaryPointValue& xc, double& becke_seed, int* error,
    bool bound_point = false) {
  const size_t np = view.npoint;
#if !defined(GENERATIVEQC_NATIVE_STAGED_POINT)
  double rho[2]{view.features[p], view.features[5 * np + p]}, g[2][3]{}, tau[2]{};
  // Consume the emitted ingredient layout, never a functional's numeric code.
  if (stationary_coefficients > 1)
    for (size_t s = 0; s < 2; ++s)
      for (size_t k = 0; k < 3; ++k) g[s][k] = view.features[(5 * s + k + 1) * np + p];
  if (stationary_coefficients == 5)
    for (size_t s = 0; s < 2; ++s) tau[s] = view.features[(5 * s + 4) * np + p];
#endif
  // The exact shared SCF point model, including vacuum/spin boundaries.
  xc = StationaryPointValue{};
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
  // A zero stride denotes the owned typed point tile. A positive stride
  // denotes borrowed six-channel nonlocal cotangents, as in fused geometry.
  if (!external || *error) { atomicExch(error, 1); return false; }
  if (!external_stride)
    xc = reinterpret_cast<const StationaryPointValue*>(external)[p];
  else
#else
  if constexpr (std::is_same_v<Arithmetic, float>) {
    if (external) {
      atomicExch(error, 1);
      return false;
    }
    xc = stationary_evaluate_point_fp32(rho, g, tau);
  } else if constexpr (restricted_point) {
    static_assert(!restricted_point || stationary_restricted_point_capable);
    if (external) {
      atomicExch(error, 1);
      return false;
    }
    xc = stationary_evaluate_restricted_point(rho, g, tau);
  } else if (external)
#endif
  {
    // Nonlocal E supplies partials in total rho/sigma, explicit pair
    // coordinates and both weight legs. Device-resident callers may lend a
    // full-grid [6,stride] seed owner and select one tile by offset, avoiding
    // any host or device repack. Validate all six borrowed values before use.
    if (external_stride < external_offset ||
        np > external_stride - external_offset) {
      atomicExch(error, 1);
      return false;
    }
    const size_t ep = external_offset + p;
    double seed[6];
    for (size_t k = 0; k < 6; ++k) {
      seed[k] = external[k * external_stride + ep];
      if (!isfinite(seed[k])) {
        atomicExch(error, 1);
        return false;
      }
    }
    xc.energy = seed[5];
    for (size_t s = 0; s < 2; ++s) {
      xc.rho[s] = seed[0];
      for (size_t k = 0; k < 3; ++k) {
        const double total_gradient = stationary_coefficients > 1
            ? view.features[(k + 1) * np + p] + view.features[(k + 6) * np + p] : 0.0;
        xc.gradient[s][k] = 2.0 * seed[1] * total_gradient;
      }
    }
    for (size_t k = 0; k < 3; ++k)
      grad[3 * na + 3 * owner + k] += seed[2 + k];
  }
#if !defined(GENERATIVEQC_NATIVE_STAGED_POINT)
  else {
    // Inline and precomputed consumers must share the producer's same-spin
    // proof. Otherwise only the mixed point inherits this exact optimization.
    if constexpr (stationary_restricted_point_capable)
      xc = bound_point ? stationary_evaluate_restricted_point(rho, g, tau)
                       : stationary_evaluate_point(rho, g, tau);
    else
      xc = stationary_evaluate_point(rho, g, tau);
  }
#endif
  if (!xc.valid) {
    atomicExch(error, 1);
    return false;
  }
  becke_seed = static_cast<Arithmetic>(xc.energy) * static_cast<Arithmetic>(raw[p]);
  return true;
}

template <class Arithmetic = double>
__device__ void geometry_ao_gradient(generativeqc::dft::GridTaskView view, const double* work,
    size_t point, size_t ao_index, double weight, const StationaryPointValue& xc,
    Arithmetic* gradient) {
  const size_t stride = view.npoint * view.nactive;
  const size_t offset = point * view.nactive + ao_index;
  Arithmetic pullback[4]{};
  for (size_t spin = 0; spin < 2; ++spin) {
    Arithmetic coefficients[5]{static_cast<Arithmetic>(weight) *
                               static_cast<Arithmetic>(xc.rho[spin])}, products[4]{};
    for (size_t jet = 0; jet < stationary_jets; ++jet) {
      products[jet] = static_cast<Arithmetic>(work[(4 * spin + jet) * stride + offset]);
      if (jet) coefficients[jet] = static_cast<Arithmetic>(weight) *
                                   static_cast<Arithmetic>(xc.gradient[spin][jet - 1]);
    }
    if (stationary_coefficients == 5)
      coefficients[4] = static_cast<Arithmetic>(weight) * static_cast<Arithmetic>(xc.kinetic[spin]);
    Arithmetic local[4]{};
    ao_pullback(coefficients, products, local);
    for (size_t jet = 0; jet < stationary_jets; ++jet) pullback[jet] += local[jet];
  }
  for (size_t axis = 0; axis < 3; ++axis) {
    Arithmetic value = 0;
    for (size_t jet = 0; jet < stationary_jets; ++jet)
      value += pullback[jet] *
               static_cast<Arithmetic>(view.ao[stationary_shift[jet][axis] * stride + offset]);
    gradient[axis] = value;
  }
}

template <class Arithmetic = double, class Accumulation = double>
__device__ bool geometry_point_ao_prepared(generativeqc::dft::GridTaskView view, const double* work,
    const int64_t* ao_atoms, size_t p, size_t owner, size_t na, const double* weights,
    const StationaryPointValue& xc, Accumulation* grad, int* error) {
  const size_t n = view.nactive;
  for (size_t mu = 0; mu < n; ++mu) {
    const size_t global_ao = view.ao_ids ? view.ao_ids[mu] : mu;
    if (global_ao >= view.nao) {
      atomicExch(error, 1);
      return false;
    }
    const auto atom = ao_atoms[global_ao];
    if (atom < 0 || atom >= int64_t(na)) {
      atomicExch(error, 1);
      return false;
    }
    Arithmetic gradient[3];
    geometry_ao_gradient(view, work, p, mu, weights[p], xc, gradient);
    for (size_t k = 0; k < 3; ++k) {
      const Accumulation value = gradient[k];
      grad[3 * atom + k] -= value;
      if constexpr (std::is_same_v<Accumulation, double>)
        grad[3 * na + 3 * owner + k] += value;
    }
  }
  return true;
}

template <class Arithmetic = double>
__device__ bool geometry_point_ao(generativeqc::dft::GridTaskView view, const double* work,
    const int64_t* ao_atoms, size_t p, size_t owner, size_t na, const double* weights,
    const double* raw, const double* external, size_t external_stride, size_t external_offset,
    double* grad, double& becke_seed, int* error, Arithmetic* point_partial = nullptr,
    bool bound_point = false) {
  StationaryPointValue xc;
  if (!geometry_point_setup<false, Arithmetic>(view, p, owner, na, raw, external, external_stride, external_offset,
                            grad, xc, becke_seed, error, bound_point)) return false;
  if constexpr (std::is_same_v<Arithmetic, float>) {
    if (!point_partial) { atomicExch(error, 1); return false; }
    for (size_t coordinate = 0; coordinate < 6 * na; ++coordinate) point_partial[coordinate] = 0;
    if (!geometry_point_ao_prepared<Arithmetic>(view, work, ao_atoms, p, owner, na,
                                               weights, xc, point_partial, error)) return false;
    // Recover grid translation from the same rounded atom sums, rather than
    // independently rounding two cancelling AO traversals.
    for (size_t atom = 0; atom < na; ++atom)
      for (size_t axis = 0; axis < 3; ++axis) {
        const double value = point_partial[3 * atom + axis];
        grad[3 * atom + axis] += value;
        grad[3 * na + 3 * owner + axis] -= value;
      }
    return true;
  } else {
    return geometry_point_ao_prepared<Arithmetic>(view, work, ao_atoms, p, owner, na, weights, xc, grad, error);
  }
}

/** Evaluate one shared SCF point model per thread, before cooperative AO work.
 * Phased Becke never consumes the inline pair scratch. Its first atom channel
 * holds the point value; three grid-motion slots retain any external seed.
 * Admission guarantees these regions are disjoint, without another allocation.
 * The borrowed stream orders publication and the sticky status gates readers. */
template <bool restricted_point = false>
__global__ void geometry_point_kernel(generativeqc::dft::GridTaskView view,
    const int64_t* owners, size_t owner_offset, size_t points_per_atom, size_t na,
    const double* weights, const double* raw, const double* external,
    size_t external_stride, size_t external_offset, double* scratch,
    double* phase_seeds, int* error) {
  const size_t point = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (point >= view.npoint) return;
  if (view.error && *view.error) {
    atomicExch(error, 1);
    return;
  }
  if (*error) return;
  const int64_t owner = owners ? owners[point]
      : (points_per_atom ? int64_t((owner_offset + point) / points_per_atom) : int64_t{-1});
  if (owner < 0 || owner >= int64_t(na) || !isfinite(weights[point]) || !isfinite(raw[point])) {
    atomicExch(error, 1);
    return;
  }
  double* ws = scratch + point * 9 * na;
  for (size_t axis = 0; axis < 3; ++axis) ws[3 * na + 3 * owner + axis] = 0;
  StationaryPointValue xc;
  double seed = 0;
  if (!geometry_point_setup<restricted_point>(view, point, size_t(owner), na, raw, external,
                            external_stride, external_offset, ws, xc, seed, error)) return;
  *reinterpret_cast<StationaryPointValue*>(ws) = xc;
  phase_seeds[point] = seed;
}

struct GeometryBlockControl {
  double seed;
  int valid;
  int collective_valid;
};
static_assert(sizeof(GeometryBlockControl) == 16);
struct GeometryBlockTeam {
  int* valid = nullptr;
  __device__ size_t rank() const { return threadIdx.x; }
  __device__ size_t size() const { return blockDim.x; }
  __device__ void sync() const { __syncthreads(); }
  __device__ bool all(bool value) const {
    if (!value) atomicExch(valid, 0);
    sync();
    const bool result = *valid != 0;
    sync();  // all readers finish before a later vote can clear the shared flag
    return result;
  }
};
/** Consume the published AO panel once, with one writer for both atom channels.
 * Validated AO labels may be repeated, noncontiguous or unordered. Each atom's
 * subtraction and the owner's grid-motion sum retain the original AO order.
 * Keep both accumulators private across consecutive columns of one atom: the
 * common atom-grouped maps then avoid per-AO global gradient reads/writes.
 * Unordered maps flush/reload each run, preserving the same per-atom order. */
template <class Arithmetic, class Accumulation>
__device__ void geometry_reduce_ao_panel(generativeqc::dft::GridTaskView view,
    const int64_t* ao_atoms, size_t owner, size_t na, const Arithmetic* ao_gradient,
    Accumulation* grad, size_t ao_begin, size_t ao_count) {
  const size_t grid_coordinate = 3 * na + 3 * owner;
  Accumulation grid_gradient[3]{grad[grid_coordinate], grad[grid_coordinate + 1],
                          grad[grid_coordinate + 2]};
  size_t previous_atom = na;
  Accumulation atom_gradient[3]{};
  for (size_t local = 0; local < ao_count; ++local) {
    const size_t ao_index = ao_begin + local;
    const size_t global_ao = view.ao_ids ? view.ao_ids[ao_index] : ao_index;
    const size_t atom = size_t(ao_atoms[global_ao]);
    if (atom != previous_atom) {
      if (previous_atom != na)
        for (size_t axis = 0; axis < 3; ++axis)
          grad[3 * previous_atom + axis] = atom_gradient[axis];
      for (size_t axis = 0; axis < 3; ++axis)
        atom_gradient[axis] = grad[3 * atom + axis];
      previous_atom = atom;
    }
    for (size_t axis = 0; axis < 3; ++axis) {
      const Arithmetic value = ao_gradient[3 * local + axis];
      atom_gradient[axis] -= value;
      grid_gradient[axis] += value;
    }
  }
  if (previous_atom != na)
    for (size_t axis = 0; axis < 3; ++axis)
      grad[3 * previous_atom + axis] = atom_gradient[axis];
  for (size_t axis = 0; axis < 3; ++axis)
    grad[grid_coordinate + axis] = grid_gradient[axis];
}
template<bool precomputed_point, class Arithmetic = double>
__global__ void geometry_cooperative_kernel(generativeqc::dft::GridTaskView view, const double* work,
                                const int64_t* ao_atoms, const int64_t* owners,
                                size_t owner_offset, size_t points_per_atom,
                                const double* centers, size_t na, const double* weights,
                                const double* raw, const double* external,
                                size_t external_stride, size_t external_offset,
                                size_t geometry_lanes, double* partial, double* scratch,
                                const generativeqc_grid_adjoint::CenterPair* center_pairs, int* error,
                                double* phase_seeds, bool bound_point, const double* atomic_radii,
                                size_t phase_ao_capacity,
                                size_t pair_rows) {
  // Lanes remain point workers. A whole block cooperates on one worker's panel.
  const size_t lane = blockIdx.x;
  if (lane >= geometry_lanes) return;
  if (view.error && *view.error) {
    if (threadIdx.x == 0) atomicExch(error, 1);
    return;
  }
  extern __shared__ double geometry_pair_storage[];
  using PairState = generativeqc_grid_adjoint::BasicPointPair<Arithmetic>;
  auto* states = reinterpret_cast<PairState*>(geometry_pair_storage);
  // Pair state is dead until AO/grid-motion publication completes. Reuse it
  // for one XC value and one ordered AO panel, without increasing admission.
  constexpr size_t point_words = (sizeof(StationaryPointValue) + sizeof(double) - 1) / sizeof(double);
  static_assert(alignof(StationaryPointValue) <= alignof(double));
  const size_t pair_capacity = na <= stationary_becke_retained_max_atoms
      ? na * (na - 1) / 2 : pair_rows * (2 * na - pair_rows - 1) / 2;
  // Fit a bounded AO chunk, not the entire basis. A slightly larger basis
  // must not serialize every pullback when the same shared arena can serve
  // successive chunks. Point storage remains live across all chunks; pair
  // storage is still dead until the final collective barrier below.
  const size_t pair_bytes = pair_capacity * sizeof(PairState);
  const size_t point_bytes = point_words * sizeof(double);
  // A phased launch without inline Becke reserves only an XC value and AO
  // panel. Its CUDA launch supplies the capacity of that smaller arena.
  const size_t inline_ao_capacity = pair_bytes > point_bytes
      ? (pair_bytes - point_bytes) / (3 * sizeof(Arithmetic)) : 0;
  const size_t ao_capacity = phase_ao_capacity ? phase_ao_capacity : inline_ao_capacity;
  const bool cooperative_ao = ao_capacity != 0;
  auto* point_value = reinterpret_cast<StationaryPointValue*>(geometry_pair_storage);
  auto* ao_gradient = reinterpret_cast<Arithmetic*>(geometry_pair_storage + point_words);
  __shared__ GeometryBlockControl control;
  double* grad = partial + lane * 9 * na;
  double* ws = scratch + lane * 9 * na;
  auto* distances = reinterpret_cast<std::array<Arithmetic, 4>*>(ws + 5 * na);
  auto* zeros = reinterpret_cast<size_t*>(ws + 4 * na);
  for (size_t k = threadIdx.x; k < 9 * na; k += blockDim.x) grad[k] = 0;
  __syncthreads();
  for (size_t p = lane; p < view.npoint; p += geometry_lanes) {
    const int64_t owner = owners ? owners[p]
        : (points_per_atom ? int64_t((owner_offset + p) / points_per_atom) : int64_t{-1});
    if (threadIdx.x == 0) {
      control.collective_valid = 1;
      control.valid = owner >= 0 && owner < int64_t(na) && isfinite(weights[p]) && isfinite(raw[p]);
      // A concurrent CTA may set sticky status: keep this CTA's participation uniform.
      if constexpr (precomputed_point) control.valid = control.valid && !*error;
      if (control.valid) {
        if constexpr (precomputed_point) {
#if defined(GENERATIVEQC_NATIVE_STAGED_POINT)
          control.valid = geometry_point_setup(view, p, owner, na, raw, external,
              external_stride, external_offset, grad, *point_value, control.seed, error);
#else
          *point_value = *reinterpret_cast<const StationaryPointValue*>(ws);
          control.seed = phase_seeds[p];
          for (size_t axis = 0; axis < 3; ++axis)
            grad[3 * na + 3 * owner + axis] += ws[3 * na + 3 * owner + axis];
#endif
          if (control.valid && !cooperative_ao)
            control.valid = geometry_point_ao_prepared(view, work, ao_atoms, p, owner, na,
                                                       weights, *point_value, grad, error);
        } else {
          if (cooperative_ao)
            control.valid = geometry_point_setup<false, Arithmetic>(view, p, owner, na, raw, external,
                external_stride, external_offset, grad, *point_value, control.seed, error, bound_point);
          else
            control.valid = geometry_point_ao<Arithmetic>(view, work, ao_atoms, p, owner, na, weights, raw, external,
                external_stride, external_offset, grad, control.seed, error,
                reinterpret_cast<Arithmetic*>(ws + 5 * na), bound_point);
        }
      }
    }
    __syncthreads();
    if (!control.valid) {
      if (threadIdx.x == 0) atomicExch(error, 1);
      return;
    }
    if (cooperative_ao) {
      auto* point_partial = reinterpret_cast<float*>(ws + 5 * na);
      if constexpr (std::is_same_v<Arithmetic, float>) {
        if (threadIdx.x == 0)
          for (size_t coordinate = 0; coordinate < 6 * na; ++coordinate)
            point_partial[coordinate] = 0;
      }
      for (size_t begin = 0; begin < view.nactive; begin += ao_capacity) {
        const size_t count = std::min(ao_capacity, view.nactive - begin);
        for (size_t local = threadIdx.x; local < count; local += blockDim.x) {
          const size_t ao_index = begin + local;
          const size_t global_ao = view.ao_ids ? view.ao_ids[ao_index] : ao_index;
          if (global_ao >= view.nao || ao_atoms[global_ao] < 0 || ao_atoms[global_ao] >= int64_t(na)) {
            atomicExch(&control.collective_valid, 0);
            continue;
          }
          geometry_ao_gradient<Arithmetic>(view, work, p, ao_index, weights[p], *point_value,
                                           ao_gradient + 3 * local);
        }
        __syncthreads();
        if (!control.collective_valid) {
          if (threadIdx.x == 0) atomicExch(error, 1);
          return;
        }
        // Publish chunks in original AO order, including atom runs spanning
        // chunk boundaries and arbitrary indexed maps. Do not tree-reduce or
        // atomically accumulate floating-point gradients.
        if (threadIdx.x == 0) {
          if constexpr (std::is_same_v<Arithmetic, float>)
            geometry_reduce_ao_panel(view, ao_atoms, size_t(owner), na, ao_gradient,
                                     point_partial, begin, count);
          else
            geometry_reduce_ao_panel(view, ao_atoms, size_t(owner), na, ao_gradient,
                                     grad, begin, count);
        }
        // Readers retire before the next AO producer reuses the same panel.
        __syncthreads();
      }
      if constexpr (std::is_same_v<Arithmetic, float>) {
        // Recover translation once from the same rounded point-local atom
        // sums, after every chunk has contributed to them.
        if (threadIdx.x == 0)
          for (size_t atom = 0; atom < na; ++atom)
            for (size_t axis = 0; axis < 3; ++axis) {
              const double value = point_partial[3 * atom + axis];
              grad[3 * atom + axis] += value;
              grad[3 * na + 3 * owner + axis] -= value;
            }
      }
      // Every reader must finish before Becke overwrites the aliased panel.
      __syncthreads();
    }
    if constexpr (precomputed_point) {
      // Compile out both the point model and inline Becke from this consumer:
      // neither their registers nor their control flow belong to an AO CTA.
      continue;
    } else {
      if (phase_seeds) {
        if (threadIdx.x == 0) phase_seeds[p] = control.seed;
        continue;
      }
      bool valid;
      if constexpr (std::is_same_v<Arithmetic, float>) {
        auto* typed_ws = reinterpret_cast<float*>(ws);
        auto* point_gradient = reinterpret_cast<float*>(ws + 7 * na);
        for (size_t coordinate = threadIdx.x; coordinate < 3 * na; coordinate += blockDim.x)
          point_gradient[coordinate] = 0;
        __syncthreads();
        valid = na <= stationary_becke_retained_max_atoms
            ? generativeqc_grid_adjoint::contract_point_cooperative(
                view.points + 3 * p, centers, na, owner, float(control.seed), point_gradient,
                typed_ws, typed_ws + na, typed_ws + 2 * na, typed_ws + 3 * na, zeros, distances,
                states, GeometryBlockTeam{}, local_norm_fp32, local_ratio_fp32, local_log_fp32,
                local_becke_fp32, center_pairs, local_ratio_prepared_fp32, atomic_radii)
            : generativeqc_grid_adjoint::contract_point_tiled_cooperative(
                view.points + 3 * p, centers, na, owner, float(control.seed), point_gradient,
                typed_ws, typed_ws + na, typed_ws + 2 * na, typed_ws + 3 * na, zeros, distances,
                states, pair_rows, GeometryBlockTeam{&control.collective_valid},
                local_norm_fp32, local_ratio_fp32, local_log_fp32, local_becke_fp32,
                center_pairs, local_ratio_prepared_fp32, atomic_radii);
        if (valid && threadIdx.x == 0)
          for (size_t atom = 0; atom < na; ++atom) {
            if (atom == size_t(owner)) continue;
            for (size_t axis = 0; axis < 3; ++axis) {
              const double value = point_gradient[3 * atom + axis];
              grad[6 * na + 3 * atom + axis] += value;
              grad[6 * na + 3 * owner + axis] -= value;
            }
          }
        __syncthreads();
      } else {
        valid = na <= stationary_becke_retained_max_atoms
          ? generativeqc_grid_adjoint::contract_point_cooperative(
              view.points + 3 * p, centers, na, owner, control.seed, grad + 6 * na, ws, ws + na,
              ws + 2 * na, ws + 3 * na, zeros, distances, states, GeometryBlockTeam{},
              local_norm, local_ratio, local_log, local_becke, center_pairs, local_ratio_prepared, atomic_radii)
          : generativeqc_grid_adjoint::contract_point_tiled_cooperative(
              view.points + 3 * p, centers, na, owner, control.seed, grad + 6 * na, ws, ws + na,
              ws + 2 * na, ws + 3 * na, zeros, distances, states, pair_rows,
              GeometryBlockTeam{&control.collective_valid}, local_norm, local_ratio, local_log, local_becke,
              center_pairs, local_ratio_prepared, atomic_radii);
      }
      if (!valid) {
        if (threadIdx.x == 0) atomicExch(error, 1);
        return;
      }
    }
  }
  for (size_t k = threadIdx.x; k < 9 * na; k += blockDim.x) finite(grad[k], error, 0);
}
template <class Arithmetic>
__global__ void geometry_kernel(generativeqc::dft::GridTaskView view, const double* work,
                                const int64_t* ao_atoms, const int64_t* owners,
                                size_t owner_offset, size_t points_per_atom,
                                const double* centers, size_t na, const double* weights,
                                const double* raw, const double* external,
                                size_t external_stride, size_t external_offset,
                                size_t geometry_lanes, double* partial, double* scratch,
                                const generativeqc_grid_adjoint::CenterPair* center_pairs, int* error,
                                bool bound_point, const double* atomic_radii) {
  const size_t lane = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (lane >= geometry_lanes) return;
  // Same-stream consumers may receive a resident grid tile before a host
  // error publication gate. Propagate the producer's sticky device status into
  // the stationary owner before reading AO/features so one later drain can
  // validate both stages without duplicating scientific arithmetic.
  if (view.error && *view.error) {
    if (lane == 0) atomicExch(error, 1);
    return;
  }
  const size_t np = view.npoint;
  double* grad = partial + lane * 9 * na;
  for (size_t k = 0; k < 9 * na; ++k) grad[k] = 0;
  double* ws = scratch + lane * 9 * na;
  // Typed scratch fits within the owner's charged double-precision arena.
  // Keep the integer segment aligned and atomically publish only FP64 sums.
  auto* distances = reinterpret_cast<std::array<Arithmetic, 4>*>(ws + 5 * na);
  auto* zeros = reinterpret_cast<size_t*>(ws + 4 * na);
  auto* typed_ws = reinterpret_cast<Arithmetic*>(ws);
  for (size_t p = lane; p < np; p += geometry_lanes) {
    const int64_t owner =
        owners ? owners[p]
               : (points_per_atom ? int64_t((owner_offset + p) / points_per_atom) : int64_t{-1});
    if (owner < 0 || owner >= int64_t(na) || !isfinite(weights[p]) || !isfinite(raw[p])) {
      atomicExch(error, 1);
      return;
    }
    double becke_seed = 0;
    // AO point sums borrow the later Becke distance segment. The phases are
    // serial within one lane; FP32 point sums widen once, not once per AO.
    auto* point_partial = reinterpret_cast<Arithmetic*>(ws + 5 * na);
    if (!geometry_point_ao<Arithmetic>(view, work, ao_atoms, p, owner, na, weights, raw, external,
                           external_stride, external_offset, grad, becke_seed, error, point_partial,
                           bound_point)) return;
    bool valid;
    if constexpr (std::is_same_v<Arithmetic, float>) {
      // Float distances end at byte 56*na; the 12*na point-adjoint bytes fit
      // before the charged 72*na lane boundary. Global sums remain FP64.
      auto* point_gradient = reinterpret_cast<float*>(ws + 7 * na);
      for (size_t coordinate = 0; coordinate < 3 * na; ++coordinate) point_gradient[coordinate] = 0;
      valid = generativeqc_grid_adjoint::contract_point_prepared(view.points + 3 * p, centers, na, owner,
          float(becke_seed), point_gradient, typed_ws, typed_ws + na, typed_ws + 2 * na,
          typed_ws + 3 * na, zeros, distances, local_norm_fp32, local_ratio_fp32,
          local_log_fp32, local_becke_fp32, center_pairs, local_ratio_prepared_fp32, atomic_radii);
      if (valid)
        for (size_t atom = 0; atom < na; ++atom) {
          if (atom == size_t(owner)) continue;
          for (size_t axis = 0; axis < 3; ++axis) {
            const double value = point_gradient[3 * atom + axis];
            grad[6 * na + 3 * atom + axis] += value;
            grad[6 * na + 3 * owner + axis] -= value;
          }
        }
    } else {
      valid = generativeqc_grid_adjoint::contract_point_prepared(view.points + 3 * p, centers, na, owner,
          becke_seed, grad + 6 * na, typed_ws, typed_ws + na, typed_ws + 2 * na,
          typed_ws + 3 * na, zeros, distances, local_norm, local_ratio,
          local_log, local_becke, center_pairs, local_ratio_prepared, atomic_radii);
    }
    if (!valid) {
      atomicExch(error, 1);
      return;
    }
  }
  for (size_t k = 0; k < 9 * na; ++k) finite(grad[k], error, 0);
}
__global__ void geometry_reduce(const double* partial, size_t na, size_t geometry_lanes, double* output, int* error) {
  if (*error) return;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 9 * na) return;
  const size_t stride = 9 * na;
  double sum = 0;
  size_t lane = 0;
  // Only 9*na columns exist, so each lane is latency-bound. Issue a batch of
  // independent loads, then add them in the original lane order: the same
  // left-to-right FP64 sum, with sixteen loads in flight instead of one.
  for (; lane + 16 <= geometry_lanes; lane += 16) {
    double value[16];
#pragma unroll
    for (unsigned k = 0; k < 16; ++k) value[k] = partial[(lane + k) * stride + i];
#pragma unroll
    for (unsigned k = 0; k < 16; ++k) sum += value[k];
  }
  for (; lane < geometry_lanes; ++lane) sum += partial[lane * stride + i];
  output[i] = finite(output[i] + sum, error, 0);
}

}  // namespace generativeqc_stationary_cuda
"""


def emit_stationary_reduction_cuda(
    plan: StationaryGradientPlan, *, include_external: bool = False
) -> str:
    """Specialize the authoritative ordered TensorIR sum for native source storage."""
    lines = [
        "namespace generativeqc_stationary_cuda {",
        "__global__ void source_reduce(const double* input, size_t na, double* output, int* error) {",
        "  if (*error) return;",
    ]
    sources = stationary_runtime_sources(plan, include_external=include_external)
    if plan.source_names != sources:
        # ECP/range/nonlocal sources still have separately owned providers.
        lines += ["  atomicExch(error, 1);", "}", "}", ""]
        return "\n".join(lines)
    program = plan.reduction_program(atoms=1)
    result = program.outputs["gradient"]
    if (
        result.op != "add"
        or result.spec.shape != (1, 3)
        or result.spec.dtype != "float64"
        or tuple(node.attrs.get("name") for node in result.inputs) != sources
        or any(
            node.op != "input" or node.spec.shape != (1, 3) for node in result.inputs
        )
    ):
        raise ValueError("unsupported stationary native reduction program")
    lines += [
        f"  // stationary-reduction-program: {program.logical_hash}",
        "  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (i >= 3 * na) return;",
        "  double sum = 0;",
    ]
    for node, coefficient in zip(
        result.inputs, result.attrs["coefficients"], strict=True
    ):
        slot = sources.index(node.attrs["name"])
        lines.append(
            f"  sum += {exact_cuda_literal(coefficient)} * input[{slot} * 3 * na + i];"
        )
    lines += ["  output[i] = finite(sum, error, 0);", "}", "}", ""]
    return "\n".join(lines)


def emit_stationary_scientific_kernels(
    plan: typing.Any,
    *,
    include_reduction: bool = True,
    staged_point: bool = False,
    include_external: bool = False,
) -> str:
    """Emit XC geometry with an optional independently compiled final reduction."""
    return (
        emit_stationary_weight_cuda(
            plan,
            include_plan_identity=not staged_point,
            include_external=include_external,
        )
        + _STATIONARY_SCIENTIFIC_KERNELS
        + (
            emit_stationary_reduction_cuda(plan, include_external=include_external)
            if include_reduction
            else ""
        )
    )


QUALIFIED_SP_COMPONENTS = ("", "x", "y", "z")
QUALIFIED_SPD_COMPONENTS = ("", "x", "xx", "xy", "xz", "y", "yy", "yz", "z", "zz")
QUALIFIED_SPD_AOT_SHARD_WIDTH = 16
QUALIFIED_SPD_AOT_SHARDS = 23
QUALIFIED_FUNCTIONALS = tuple(
    sorted({code for _, code, _, legacy, _ in STATIONARY_AOT_BUILD_PROFILES if legacy})
)
QUALIFIED_SPINS = ("unpolarized", "polarized")
QUALIFIED_PARTITION_ITERATIONS = 3


@dataclass(frozen=True, slots=True)
class StationaryAotProfile:
    """Build/package profile selected at runtime only by exact plan identity."""

    name: str
    functional: int
    method: str
    spin: str
    legacy: bool = False
    # Composite default-grid plans bind the actual native point-model domain.
    # Keep that identity explicit; a matching functional code is insufficient.
    point_model: str = SCF_POINT_MODEL

    @property
    def plan(self) -> StationaryGradientPlan:
        """Lower the packaged electronic graph, not the full corrected method."""
        # Automatic registrations reuse their energy owner's exact work domain.
        # The profile identifies package contents; it does not grant capability.
        method = (
            automatic_method(self.method, spin=self.spin)
            if self.name.startswith("libxc_") and self.point_model != RANGE_WORK_DOMAIN
            else resolve_method(self.method, spin=self.spin)
        )
        if self.point_model == RANGE_WORK_DOMAIN:
            # Published range points can serve dispersion-corrected methods,
            # including WB97X-D's Chai–Head-Gordon correction. Geometry-only
            # corrections are composed by their separate post-SCF owner.
            method = replace(
                method,
                primitives=tuple(
                    primitive
                    for primitive in method.primitives
                    if not isinstance(primitive, DispersionCorrectionPrimitive)
                ),
            )
        return StationaryGradientPlan(
            method,
            StationaryMeanField(self.point_model),
        )


QUALIFIED_STATIONARY_AOT_PROFILES = tuple(
    StationaryAotProfile(
        name, functional, method, spin, legacy, point_model or SCF_POINT_MODEL
    )
    for name, functional, method, legacy, point_model in STATIONARY_AOT_BUILD_PROFILES
    for spin in QUALIFIED_SPINS
)
QUALIFIED_STATIONARY_AOT_PROFILE_NAMES = tuple(
    f"{profile.name}_{'rks' if profile.spin == 'unpolarized' else 'uks'}"
    for profile in QUALIFIED_STATIONARY_AOT_PROFILES
)
# Discovery must remain cheap: do not lower hundreds of MethodIRs merely to
# choose a bounded package. The selected graph is authenticated during emission.
AUTOMATIC_STATIONARY_AOT_PROFILE_NAMES = tuple(
    f"libxc_{entry.code}_{spin}"
    for entry in (*automatic_registry_entries(), *range_points())
    for spin in ("rks", "uks")
)
AVAILABLE_STATIONARY_AOT_PROFILE_NAMES = (
    QUALIFIED_STATIONARY_AOT_PROFILE_NAMES + AUTOMATIC_STATIONARY_AOT_PROFILE_NAMES
)
STATIONARY_AOT_ASSETS = (
    "src/dft/stationary_gradient_cuda.cuh",
    "src/dft/becke_scaled_policy.hpp",
    "src/dft/grid_task_view.cuh",
    "src/dft/xc_point.hpp",
    "src/dft/generated_point_ad.hpp",
    "src/dft/xc_point_mixed.hpp",
    "src/integrals/eri_geometry.hpp",
    "src/integrals/range_moments.hpp",
    "src/tensor/cuda_runtime.cuh",
    "src/runtime/bounded_workspace.hpp",
    "src/runtime/cuda_resources.cuh",
    "src/runtime/cuda_device_scope.hpp",
    "src/runtime/resource_cuda.cuh",
    "src/runtime/resource_ledger.hpp",
    "src/runtime/resource_usage.hpp",
    "src/runtime/residency_boundaries.hpp",
    "src/runtime/residency_observer.hpp",
    "src/tensor/cuda_error.hpp",
    "src/tensor/metrics.hpp",
    "src/runtime/allocation_measurement.hpp",
)


def qualified_sp_requests() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return the molecule-independent stationary s/p derivative inventory."""
    from itertools import product

    domain = QUALIFIED_SP_COMPONENTS
    return tuple(
        [
            (operator, components)
            for operator in ("overlap", "kinetic", "nuclear_attraction")
            for components in product(domain, repeat=2)
        ]
        + [("four_center_eri", components) for components in product(domain, repeat=4)]
        + [("nuclear", ())]
    )


@dataclass(frozen=True)
class StationaryCudaPrimitiveDemand:
    """Reachable primitive roots and their unchanged task-kind ABI."""

    requests: tuple[tuple[str, tuple[str, ...]], ...]
    component_mode: bool
    integral_derivatives: bool


def plan_stationary_cuda_primitive_demand(
    requests: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    component_mode: bool,
    native_integrals_required: bool,
    packaged: bool,
) -> StationaryCudaPrimitiveDemand:
    """Project JIT roots only when the complete native producer is mandatory.

    The native producer owns one-electron, Pulay, J and K derivatives, not the
    nuclear repulsion derivative. Its failure must reject the endpoint, never
    execute a pruned AO-task fallback. Small domains retain that fallback even
    if a native producer is usually available. Packaged artifacts retain their
    full inventory and numbering: selecting AOT must not trigger new emission.

    This removes compilation work, not executed integrals or scientific sources.
    Basis capability and native resource admission remain caller obligations.
    """
    if any(
        type(flag) is not bool
        for flag in (component_mode, native_integrals_required, packaged)
    ):
        raise TypeError("stationary primitive demand flags must be boolean")
    if native_integrals_required and not packaged:
        if ("nuclear", ()) not in requests:
            raise ValueError("stationary primitive inventory omits nuclear repulsion")
        return StationaryCudaPrimitiveDemand((("nuclear", ()),), False, False)
    return StationaryCudaPrimitiveDemand(requests, component_mode, True)


def _qualified_component_aot_domain(
    component_domain: typing.Iterable[str] | None,
) -> tuple[str, ...] | None:
    if component_domain is None:
        return None
    domain = tuple(component_domain)
    if domain != QUALIFIED_SPD_COMPONENTS:
        raise NotImplementedError(
            "packaged stationary component CUDA currently qualifies the full s/p/d domain only"
        )
    return domain


def _profile_stem(profile: StationaryAotProfile) -> str:
    return f"{profile.name}_{'rks' if profile.spin == 'unpolarized' else 'uks'}"


@lru_cache(maxsize=16)
def _qualified_aot_profile(name: str) -> StationaryAotProfile:
    match = re.fullmatch(r"libxc_([1-9][0-9]*)_(rks|uks)", name)
    if match:
        code = int(match[1])
        for point in range_points():
            if code == point.code:
                return StationaryAotProfile(
                    f"libxc_{code}",
                    code,
                    point.plan.method.identifier,
                    "unpolarized" if match[2] == "rks" else "polarized",
                    point_model=RANGE_WORK_DOMAIN,
                )
        functional = automatic_functional_name(code)
        return StationaryAotProfile(
            f"libxc_{code}",
            code,
            functional,
            "unpolarized" if match[2] == "rks" else "polarized",
            point_model=automatic_scf_domain(functional),
        )
    matches = tuple(
        profile
        for profile in QUALIFIED_STATIONARY_AOT_PROFILES
        if _profile_stem(profile) == name
    )
    if len(matches) != 1:
        raise ValueError(f"unknown stationary AOT profile {name!r}")
    return matches[0]


def stationary_aot_profile_for_plan(
    functional: int, spin: str, plan: StationaryGradientPlan
) -> StationaryAotProfile | None:
    """Find exact catalog coverage without loading or weakening package provenance.

    Absence means that the caller may choose its bounded JIT path. Coverage is
    not artifact availability: a missing, stale or corrupt declared package must
    still fail in the loader, rather than silently triggering a compiler.
    """

    if type(functional) is not int:
        raise TypeError("AOT stationary functional code must be an integer")
    if spin not in QUALIFIED_SPINS:
        raise ValueError("AOT stationary spin must be unpolarized or polarized")
    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError("stationary CUDA AOT requires StationaryGradientPlan")
    matches = tuple(
        profile
        for profile in QUALIFIED_STATIONARY_AOT_PROFILES
        if profile.functional == functional
        and profile.spin == spin
        and profile.plan.identity == plan.identity
    )
    automatic = f"libxc_{functional}_{'rks' if spin == 'unpolarized' else 'uks'}"
    if automatic in AUTOMATIC_STATIONARY_AOT_PROFILE_NAMES:
        profile = _qualified_aot_profile(automatic)
        if profile.plan.identity == plan.identity:
            matches += (profile,)
    if len(matches) > 1:
        raise ValueError("stationary CUDA AOT plan identity has duplicate profiles")
    return matches[0] if matches else None


def _qualified_aot_profile_for_plan(
    functional: int, spin: str, plan: StationaryGradientPlan
) -> StationaryAotProfile:
    """Require exact catalog coverage for loading a declared package artifact."""
    profile = stationary_aot_profile_for_plan(functional, spin, plan)
    if profile is None:
        raise ValueError("stationary CUDA AOT plan identity is not packaged")
    return profile


def _legacy_profile(functional: int, spin: str) -> StationaryAotProfile:
    if type(functional) is not int or functional not in QUALIFIED_FUNCTIONALS:
        raise ValueError("AOT stationary functional must be 0, 1, or 2")
    if spin not in QUALIFIED_SPINS:
        raise ValueError("AOT stationary spin must be unpolarized or polarized")
    profiles = tuple(
        p
        for p in QUALIFIED_STATIONARY_AOT_PROFILES
        if p.functional == functional and p.spin == spin and p.legacy
    )
    if len(profiles) != 1:
        raise ValueError("legacy stationary CUDA AOT inventory is missing or ambiguous")
    return profiles[0]


def _qualified_aot_plan(functional: int, spin: str) -> StationaryGradientPlan:
    """Legacy semilocal profile helper retained for existing package tooling."""

    return _legacy_profile(functional, spin).plan


def _stationary_aot_name(
    functional: int,
    spin: str,
    *,
    component_domain: typing.Iterable[str] | None = None,
    plan: StationaryGradientPlan | None = None,
) -> str:
    domain = _qualified_component_aot_domain(component_domain)
    profile = (
        _legacy_profile(functional, spin)
        if plan is None
        else _qualified_aot_profile_for_plan(functional, spin, plan)
    )
    base = _profile_stem(profile)
    return base if domain is None else f"{base}_spd"


def stationary_aot_profile_plan_identity(profile: str) -> str:
    """Return the exact plan identity of one named build/package profile."""

    return _qualified_aot_profile(profile).plan.identity


def stationary_aot_profile_weight_programs(profile: str) -> dict[str, str]:
    """Generate weight provenance offline, never during package loading/execution."""
    plan = _qualified_aot_profile(profile).plan
    return {
        source: plan.integral_block(source, terms=1).weights.logical_hash
        for source in (*_FUSED_WEIGHT_SOURCES, "exact_exchange")
        if source in stationary_runtime_sources(plan)
    }


def stationary_aot_manifest_integrity(metadata: typing.Mapping[str, object]) -> str:
    """Bind every build-record field without reconstructing scientific IR.

    This detects record corruption under the trusted-build-manifest model; it
    is an integrity checksum, not an authenticity signature. Its own field is
    excluded, so the writer and cold loader hash the same complete payload.
    """
    return canonical_hash(
        {
            "schema": "generativeqc.stationary-cuda-aot.manifest-integrity.v1",
            "manifest": {
                key: value
                for key, value in metadata.items()
                if key != "manifest_integrity_sha256"
            },
        }
    )


STATIONARY_AOT_LIBRARY_STEM = "generativeqc_stationary_force"
STATIONARY_AOT_BUNDLE_SCHEMA = "generativeqc.stationary-cuda-aot.v4"


def _stationary_file_identity(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=8)
def _hash_stationary_bundle(
    path: Path, identity: tuple[int, int, int, int, int]
) -> str:
    digest = file_hash(path)
    if _stationary_file_identity(path) != identity:
        raise ValueError("stationary CUDA AOT binary changed during validation")
    return digest


def stationary_aot_bundle_fingerprint(path: Path) -> tuple[str, int]:
    """Reuse the digest across profile admissions, not across file mutations."""
    identity = _stationary_file_identity(path)
    digest = _hash_stationary_bundle(path, identity)
    if _stationary_file_identity(path) != identity:
        raise ValueError("stationary CUDA AOT binary changed during validation")
    return digest, identity[2]


def stationary_aot_symbol_prefix(name: str) -> str:
    """Return the packaged entry namespace for an exact profile and domain name."""
    return f"generativeqc_aot_{name}_"


def stationary_wrapper_aliases(
    wrapper: str,
    runtime: str,
    prefix: str,
    *,
    transport: str = "",
    component_adapter: bool = False,
) -> str:
    """Isolate generated wrapper symbols without renaming shared primitive owners."""
    identifiers = set(
        re.findall(r"\bstationary_[A-Za-z0-9_]+\b", wrapper + runtime + transport)
    )
    identifiers.update(re.findall(r"\bgenerativeqc_grid_[A-Za-z0-9_]+\b", wrapper))
    identifiers.discard("generativeqc_grid_pair_geometry")
    identifiers.update(
        ("generativeqc_stationary_cuda", "StationaryPointValue", "ao_pullback")
    )
    identifiers.update(
        f"{name}{suffix}"
        for name in (
            "local_ratio_geometry",
            "local_ratio_prepared",
            "local_norm",
            "local_ratio",
            "local_log",
            "local_becke",
        )
        for suffix in ("", "_fp32")
    )
    # The s/p kernel owns this symbol globally; in s/p/d it is a private
    # dispatch adapter calling the same shared numbered shards in every wrapper.
    if component_adapter:
        identifiers.add("first_derivative")
    return "\n".join(f"#define {name} {prefix}{name}" for name in sorted(identifiers))


def emit_stationary_bundled_wrapper_cuda(
    profile: str,
    *,
    component: bool,
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    source_cache: Path | None = None,
) -> str:
    """Emit one exact-plan wrapper for the combined force artifact."""
    emitter = (
        emit_stationary_profile_component_aot_wrapper_cuda
        if component
        else emit_stationary_profile_aot_wrapper_cuda
    )
    wrapper = emitter(profile, iterations=iterations, source_cache=source_cache)
    name = f"{profile}_spd" if component else profile
    runtime = asset_path("src/dft/stationary_gradient_cuda.cuh").read_text()
    aliases = stationary_wrapper_aliases(
        wrapper,
        runtime,
        stationary_aot_symbol_prefix(name),
        component_adapter=component,
    )
    return f"{aliases}\n{wrapper}"


def stationary_aot_plan_identity(functional: int, *, spin: str) -> str:
    """Return the legacy semilocal generated-plan identity."""

    return _qualified_aot_plan(functional, spin).identity


def emit_stationary_profile_aot_cuda(
    profile: str,
    *,
    primitive_source: str,
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
) -> str:
    """Emit one qualified profile-bound all-electron stationary CUDA s/p artifact."""

    if type(iterations) is not int or iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise ValueError(
            "AOT stationary CUDA currently qualifies partition_iterations=3 only"
        )
    if not isinstance(primitive_source, str) or not primitive_source:
        raise ValueError("AOT stationary CUDA requires generated primitive source")
    selected = _qualified_aot_profile(profile)
    return emit_stationary_cuda(
        primitive_source,
        functional=selected.functional,
        plan=selected.plan,
        iterations=iterations,
    )


def emit_stationary_profile_component_aot_wrapper_cuda(
    profile: str,
    *,
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    source_cache: Path | None = None,
) -> str:
    """Emit a profile wrapper linked against the shared packaged s/p/d shards."""

    if type(iterations) is not int or iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise ValueError(
            "AOT stationary CUDA currently qualifies partition_iterations=3 only"
        )
    selected = _qualified_aot_profile(profile)
    return emit_stationary_wrapper_cuda(
        functional=selected.functional,
        plan=selected.plan,
        iterations=iterations,
        source_cache=source_cache,
        primitive_shards=QUALIFIED_SPD_AOT_SHARDS,
        primitive_shard_width=QUALIFIED_SPD_AOT_SHARD_WIDTH,
    )


def emit_stationary_profile_aot_wrapper_cuda(
    profile: str,
    *,
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    source_cache: Path | None = None,
    include_reduction: bool = True,
    include_external: bool = False,
    variational_r2scan: bool = False,
    variational_split_hybrid: bool = False,
) -> str:
    """Emit an exact-plan s/p wrapper for the shared, separably compiled primitives.

    Only compilation ownership changes; primitive dispatch, scientific weights
    and the small-system integral fallback remain identical to the single TU.
    """
    if type(iterations) is not int or iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise ValueError(
            "AOT stationary CUDA currently qualifies partition_iterations=3 only"
        )
    selected = _qualified_aot_profile(profile)
    return emit_stationary_wrapper_cuda(
        functional=selected.functional,
        plan=selected.plan,
        iterations=iterations,
        source_cache=source_cache,
        include_reduction=include_reduction,
        include_external=include_external,
        variational_r2scan=variational_r2scan,
        variational_split_hybrid=variational_split_hybrid,
    )


def emit_stationary_aot_cuda(
    functional: int,
    *,
    primitive_source: str,
    spin: str = "unpolarized",
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
) -> str:
    """Emit one qualified all-electron stationary CUDA s/p artifact."""
    if type(iterations) is not int or iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise ValueError(
            "AOT stationary CUDA currently qualifies partition_iterations=3 only"
        )
    if not isinstance(primitive_source, str) or not primitive_source:
        raise ValueError("AOT stationary CUDA requires generated primitive source")
    profile = _legacy_profile(functional, spin)
    return emit_stationary_profile_aot_cuda(
        _profile_stem(profile),
        primitive_source=primitive_source,
        iterations=iterations,
    )


def emit_stationary_component_aot_wrapper_cuda(
    functional: int,
    *,
    spin: str = "unpolarized",
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    source_cache: Path | None = None,
) -> str:
    """Emit the small wrapper linked against the fixed packaged s/p/d primitive shards."""
    if type(iterations) is not int or iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise ValueError(
            "AOT stationary CUDA currently qualifies partition_iterations=3 only"
        )
    profile = _legacy_profile(functional, spin)
    return emit_stationary_profile_component_aot_wrapper_cuda(
        _profile_stem(profile), iterations=iterations, source_cache=source_cache
    )


def stationary_aot_source_identity(
    functional: int,
    *,
    primitive_source: str,
    spin: str = "unpolarized",
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
) -> str:
    """Content identity shared by checkout builds and installed s/p artifacts."""
    return canonical_hash(
        emit_stationary_aot_cuda(
            functional,
            primitive_source=primitive_source,
            spin=spin,
            iterations=iterations,
        )
    )


def _stationary_aot_contract_identity(
    profile: StationaryAotProfile,
    *,
    iterations: int,
    component_domain: tuple[str, ...] | None,
) -> str:
    if iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise ValueError(
            "AOT stationary CUDA currently qualifies partition_iterations=3 only"
        )
    domain = _qualified_component_aot_domain(component_domain)
    plan = profile.plan
    component = (
        {}
        if domain is None
        else {
            "component_domain": domain,
            "primitive_shard_width": QUALIFIED_SPD_AOT_SHARD_WIDTH,
            "primitive_shards": QUALIFIED_SPD_AOT_SHARDS,
            "primitive_schedule": "first_derivative_schedule.s/p/d",
        }
    )
    weight_sources = tuple(
        source
        for source in (*_FUSED_WEIGHT_SOURCES, "exact_exchange")
        if source in stationary_runtime_sources(plan)
    )
    return canonical_hash(
        {
            "schema": (
                "generativeqc.stationary-cuda-aot.contract.v2"
                if domain is None
                else "generativeqc.stationary-cuda-aot.contract.v3"
            ),
            "functional": profile.functional,
            "spin": profile.spin,
            "plan_identity": plan.identity,
            # Source closure validation must not reconstruct TensorIR/AD just
            # to load an already-generated artifact. Graph hashes live in its
            # build-time manifest, bound to this exact compiler/plan contract.
            "weight_sources": weight_sources,
            "partition_iterations": iterations,
            "requests": (
                qualified_sp_requests()
                if domain is None
                else {
                    "component_domain": domain,
                    "canonicalization": "first_derivative_schedule",
                }
            ),
            **component,
            "method_module": file_hash(Path(__file__)),
            "resource_module": file_hash(
                Path(__file__).with_name("stationary_resources.py")
            ),
            "compiler_sources": source_hashes(
                "common",
                "integral",
                "xc",
                "dft",
                "method",
                "tensor",
                assets=STATIONARY_AOT_ASSETS,
            ),
        }
    )


@lru_cache(maxsize=24)
def stationary_aot_profile_contract_identity(
    profile: str,
    *,
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    component_domain: tuple[str, ...] | None = None,
) -> str:
    """Identity compiler inputs for one exact package profile."""

    return _stationary_aot_contract_identity(
        _qualified_aot_profile(profile),
        iterations=iterations,
        component_domain=component_domain,
    )


@lru_cache(maxsize=12)
def stationary_aot_contract_identity(
    functional: int,
    *,
    spin: str = "unpolarized",
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    component_domain: tuple[str, ...] | None = None,
) -> str:
    """Identity every non-numeric compiler input affecting a legacy package."""

    return _stationary_aot_contract_identity(
        _legacy_profile(functional, spin),
        iterations=iterations,
        component_domain=component_domain,
    )


def load_stationary_aot_artifact(
    directory: typing.Any,
    *,
    functional: int,
    spin: str,
    plan: StationaryGradientPlan,
    architecture: str,
    iterations: int = QUALIFIED_PARTITION_ITERATIONS,
    component_domain: tuple[str, ...] | None = None,
) -> CudaArtifact:
    """Load one packaged artifact after checking its plan, domain, and binary identity."""
    domain = _qualified_component_aot_domain(component_domain)
    profile = _qualified_aot_profile_for_plan(functional, spin, plan)
    if type(architecture) is not str or not architecture.startswith("sm_"):
        raise ValueError("stationary AOT architecture must be an sm_XX identity")
    if iterations != QUALIFIED_PARTITION_ITERATIONS:
        raise NotImplementedError(
            "packaged stationary CUDA currently qualifies partition_iterations=3 only"
        )
    name = _stationary_aot_name(functional, spin, component_domain=domain, plan=plan)
    directory = Path(directory).resolve()
    manifest_path = directory / f"generativeqc_stationary_{name}.json"
    stem = STATIONARY_AOT_LIBRARY_STEM
    candidates = (
        directory / f"lib{stem}.so",
        directory / f"lib{stem}.dylib",
        directory / f"{stem}.dll",
    )
    library = next((path for path in candidates if path.is_file()), None)
    if library is None or not manifest_path.is_file():
        raise FileNotFoundError(f"missing packaged stationary CUDA artifact for {name}")
    metadata = json.loads(manifest_path.read_text())
    expected = {
        "schema": STATIONARY_AOT_BUNDLE_SCHEMA,
        "symbol_prefix": stationary_aot_symbol_prefix(name),
        "functional": functional,
        "spin": spin,
        "plan_identity": plan.identity,
        "partition_iterations": iterations,
        "contract_identity": stationary_aot_profile_contract_identity(
            _profile_stem(profile),
            iterations=iterations,
            component_domain=domain,
        ),
    }
    if domain is not None:
        expected.update(
            {
                "component_domain": list(domain),
                "primitive_shard_width": QUALIFIED_SPD_AOT_SHARD_WIDTH,
                "primitive_shards": QUALIFIED_SPD_AOT_SHARDS,
            }
        )
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"stationary CUDA AOT {key} identity mismatch")
    compilation = metadata.get("compile_contract")
    if (
        not isinstance(compilation, dict)
        or compilation.get("fp64") is not True
        or compilation.get("fmad") is not False
    ):
        raise ValueError("stationary CUDA AOT precision contract mismatch")
    architectures = metadata.get("architectures")
    if (
        not isinstance(architectures, list)
        or any(type(value) is not str for value in architectures)
        or architecture not in architectures
    ):
        raise NotImplementedError(
            f"stationary CUDA AOT artifact does not package {architecture}"
        )
    code_objects = metadata.get("code_objects")
    if not isinstance(code_objects, list) or any(
        not isinstance(item, dict)
        or set(item) != {"architecture", "kind"}
        or item["kind"] not in ("cubin", "ptx")
        for item in code_objects
    ):
        raise ValueError("stationary CUDA AOT code-object metadata is invalid")
    code_kinds = sorted(
        {item["kind"] for item in code_objects if item["architecture"] == architecture}
    )
    if not code_kinds:
        raise ValueError("stationary CUDA AOT target has no code object")
    weight_programs = metadata.get("weight_programs")
    expected_weights = tuple(
        source
        for source in (*_FUSED_WEIGHT_SOURCES, "exact_exchange")
        if source in stationary_runtime_sources(plan)
    )
    if (
        not isinstance(weight_programs, dict)
        or set(weight_programs) != set(expected_weights)
        or any(
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            for digest in weight_programs.values()
        )
    ):
        raise ValueError("stationary CUDA AOT weight-program provenance mismatch")
    digest, binary_bytes = stationary_aot_bundle_fingerprint(library)
    if (
        metadata.get("binary_sha256") != digest
        or metadata.get("binary_bytes") != binary_bytes
    ):
        raise ValueError("stationary CUDA AOT binary integrity mismatch")
    if metadata.get("manifest_integrity_sha256") != stationary_aot_manifest_integrity(
        metadata
    ):
        raise ValueError("stationary CUDA AOT manifest integrity mismatch")
    identity = {
        "schema": metadata["schema"],
        "manifest_integrity_sha256": metadata["manifest_integrity_sha256"],
        "source": metadata["source_identity"],
        "contract": metadata["contract_identity"],
        "functional": functional,
        "spin": spin,
        "plan": plan.identity,
        "weight_programs": weight_programs,
        "partition_iterations": iterations,
        **({"component_domain": list(domain)} if domain is not None else {}),
        "target": {"architecture": architecture, "code_kinds": code_kinds},
    }
    return CudaArtifact(
        library,
        {
            **metadata,
            "identity": identity,
            "key": canonical_hash(
                {"identity": identity, "binary_sha256": metadata["binary_sha256"]}
            ),
            "artifact_kind": "packaged-aot",
            "driver_ptx_jit_possible": "ptx" in code_kinds,
            "driver_ptx_jit_required": "cubin" not in code_kinds,
        },
    )


_FIRST_DERIVATIVE_DECLARATION = """#include <cuda_runtime.h>
extern __device__ bool first_derivative(
    unsigned kind, const double* e, const double* c, double* out);
"""


_DERIVATIVE_AXIS_BITS = 3
_DERIVATIVE_CENTER_BITS = 8
_DERIVATIVE_NUCLEUS_BIT = 11
_DERIVATIVE_RANK4_BIT = 12
_DERIVATIVE_KIND_SHIFT = 13
_DERIVATIVE_AXES = tuple(permutations(range(3)))


def encode_stationary_derivative_kind(
    kind: int,
    binding: typing.Any,
    *,
    rank: int,
    has_nucleus: bool,
) -> int:
    """Pack canonical derivative binding metadata into the existing task kind."""

    if type(kind) is not int or kind < 0:
        raise ValueError("stationary derivative kind must be a nonnegative integer")
    if rank not in (2, 4) or type(has_nucleus) is not bool:
        raise ValueError("stationary derivative binding requires rank two or four")
    owners = rank + int(has_nucleus)
    centers = tuple(binding.centers)
    axes = tuple(binding.axes)
    if (
        len(centers) != owners
        or sorted(centers) != list(range(owners))
        or axes not in _DERIVATIVE_AXES
    ):
        raise ValueError(
            "stationary derivative binding is not a center/axis permutation"
        )
    center_code = sum(center << (2 * slot) for slot, center in enumerate(centers))
    return (
        (kind << _DERIVATIVE_KIND_SHIFT)
        | ((rank == 4) << _DERIVATIVE_RANK4_BIT)
        | (has_nucleus << _DERIVATIVE_NUCLEUS_BIT)
        | (center_code << _DERIVATIVE_AXIS_BITS)
        | _DERIVATIVE_AXES.index(axes)
    )


def _sharded_first_derivative_adapter(shards: int, shard_width: int) -> str:
    """Dispatch bounded derivative objects while restoring public center/axis order."""

    if (
        type(shards) is not int
        or shards < 1
        or type(shard_width) is not int
        or shard_width < 1
    ):
        raise ValueError("stationary CUDA derivative shard dimensions must be positive")
    declarations = [
        "#include <cuda_runtime.h>",
        *(
            f"extern __device__ bool first_derivative_shard_{unit}("
            "unsigned kind, const double* e, const double* c, double* out);"
            for unit in range(shards)
        ),
    ]
    dispatch = [
        "  bool ok = false;",
        f"  switch (kind / {shard_width}u) {{",
        *(
            f"    case {unit}: ok = first_derivative_shard_{unit}("
            f"kind % {shard_width}u, exponents, centers, canonical); break;"
            for unit in range(shards)
        ),
        "    default: return false;",
        "  }",
        "  if (!ok) return false;",
    ]
    return "\n".join(
        [
            *declarations,
            (
                "__device__ bool first_derivative(unsigned encoded, const double* e, "
                "const double* c, double* out) {"
            ),
            f"  const unsigned axis_index = encoded & {(1 << _DERIVATIVE_AXIS_BITS) - 1}u;",
            (
                f"  const unsigned center_code = (encoded >> {_DERIVATIVE_AXIS_BITS}) & "
                f"{(1 << _DERIVATIVE_CENTER_BITS) - 1}u;"
            ),
            f"  const bool has_nucleus = ((encoded >> {_DERIVATIVE_NUCLEUS_BIT}) & 1u) != 0;",
            f"  const unsigned rank = ((encoded >> {_DERIVATIVE_RANK4_BIT}) & 1u) ? 4u : 2u;",
            f"  const unsigned kind = encoded >> {_DERIVATIVE_KIND_SHIFT};",
            "  unsigned axes[3]{};",
            "  switch (axis_index) {",
            "    case 0: axes[0]=0; axes[1]=1; axes[2]=2; break;",
            "    case 1: axes[0]=0; axes[1]=2; axes[2]=1; break;",
            "    case 2: axes[0]=1; axes[1]=0; axes[2]=2; break;",
            "    case 3: axes[0]=1; axes[1]=2; axes[2]=0; break;",
            "    case 4: axes[0]=2; axes[1]=0; axes[2]=1; break;",
            "    case 5: axes[0]=2; axes[1]=1; axes[2]=0; break;",
            "    default: return false;",
            "  }",
            "  const unsigned owners = rank + unsigned(has_nucleus);",
            "  double exponents[4]{1.0,1.0,1.0,1.0};",
            "  double centers[12]{};",
            "  double canonical[12]{};",
            "  for (unsigned center = 0; center < owners; ++center) {",
            "    const unsigned original = (center_code >> (2 * center)) & 3u;",
            "    if (original >= owners) return false;",
            "    if (center < rank) {",
            "      if (original >= rank) return false;",
            "      exponents[center] = e[original];",
            "    }",
            "    for (unsigned axis = 0; axis < 3; ++axis)",
            "      centers[3 * center + axis] = c[3 * original + axes[axis]];",
            "  }",
            *dispatch,
            "  for (unsigned j = 0; j < 12; ++j) out[j] = 0.0;",
            "  for (unsigned center = 0; center < owners; ++center) {",
            "    const unsigned original = (center_code >> (2 * center)) & 3u;",
            "    for (unsigned axis = 0; axis < 3; ++axis)",
            "      out[3 * original + axes[axis]] = canonical[3 * center + axis];",
            "  }",
            "  return true;",
            "}",
            "",
        ]
    )


def emit_stationary_wrapper_cuda(
    *,
    functional: typing.Any = None,
    pbe: typing.Any = None,
    plan: typing.Any,
    iterations: typing.Any = 3,
    declare_primitive: bool = True,
    primitive_shards: int | None = None,
    primitive_shard_width: int | None = None,
    include_reduction: bool = True,
    staged_point: bool = False,
    source_cache: Path | None = None,
    include_external: bool = False,
    variational_r2scan: bool = False,
    variational_split_hybrid: bool = False,
) -> typing.Any:
    """Emit the small method-specific TU linked against cached primitive code."""

    if source_cache is not None:
        return cached_stationary_wrapper_cuda(
            cache=source_cache,
            functional=functional,
            pbe=pbe,
            plan=plan,
            iterations=iterations,
            declare_primitive=declare_primitive,
            primitive_shards=primitive_shards,
            primitive_shard_width=primitive_shard_width,
            include_reduction=include_reduction,
            staged_point=staged_point,
            include_external=include_external,
            variational_r2scan=variational_r2scan,
            variational_split_hybrid=variational_split_hybrid,
        )[0]

    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError("stationary CUDA requires StationaryGradientPlan")
    if (primitive_shards is None) != (primitive_shard_width is None):
        raise ValueError("sharded stationary primitive metadata must be complete")
    if primitive_shards is not None and not declare_primitive:
        raise ValueError("sharded stationary primitive adapter owns its declaration")
    if primitive_shards is not None:
        if primitive_shard_width is None:
            raise ValueError("sharded stationary primitive metadata must be complete")
        primitive_declaration = _sharded_first_derivative_adapter(
            primitive_shards, primitive_shard_width
        )
    else:
        primitive_declaration = (
            _FIRST_DERIVATIVE_DECLARATION if declare_primitive else ""
        )
    semilocal = next(
        (
            primitive.functional
            for primitive in plan.method.primitives
            if type(primitive) is SemilocalXCPrimitive
        ),
        None,
    )
    return (
        primitive_declaration
        + emit_geometry_cuda(
            functional=functional,
            pbe=pbe,
            iterations=iterations,
            semilocal=semilocal,
            staged_point=staged_point,
            variational_r2scan=variational_r2scan,
            variational_split_hybrid=variational_split_hybrid,
        )
        + "namespace generativeqc_stationary_cuda {\n"
        + f"constexpr unsigned stationary_spin_blocks = {plan.spin_blocks};\n"
        + "constexpr bool stationary_native_reduction_supported = "
        + str(
            plan.source_names
            == stationary_runtime_sources(plan, include_external=include_external)
        ).lower()
        + ";\n"
        + "}\n"
        + _runtime_layout_cuda(plan, include_external=include_external)
        + emit_stationary_phased_becke_cuda(iterations=iterations)
        + '#include "dft/stationary_gradient_cuda.cuh"\n'
        + emit_stationary_scientific_kernels(
            plan,
            include_reduction=include_reduction,
            staged_point=staged_point,
            include_external=include_external,
        )
    )


def emit_stationary_cuda(
    primitive_source: typing.Any,
    *,
    functional: typing.Any = None,
    pbe: typing.Any = None,
    plan: typing.Any,
    iterations: typing.Any = 3,
) -> typing.Any:
    """Compose the legacy single-TU source for inspection and provenance tests.

    Runtime compilation uses separable CUDA objects so the large primitive
    lowering is cached independently of functional and spin specialization.
    """

    return primitive_source + emit_stationary_wrapper_cuda(
        functional=functional,
        pbe=pbe,
        plan=plan,
        iterations=iterations,
        declare_primitive=False,
    )


def cached_stationary_wrapper_cuda(
    *,
    cache: Path | None,
    plan: StationaryGradientPlan,
    functional: typing.Any = None,
    pbe: typing.Any = None,
    iterations: int = 3,
    declare_primitive: bool = True,
    primitive_shards: int | None = None,
    primitive_shard_width: int | None = None,
    include_reduction: bool = True,
    staged_point: bool = False,
    include_external: bool = False,
    variational_r2scan: bool = False,
    variational_split_hybrid: bool = False,
) -> tuple[str, dict[str, typing.Any]]:
    """Reuse target-independent lowering across AOT builds and runtime JIT.

    Every emitter selection, exact scientific plan and dependency is part of
    the recipe. GPU targets and toolchains belong exclusively to downstream
    binary identities: this emitter never reads either of them. A source hit
    cannot admit a binary for a different target or waive its integrity checks.
    """
    started = perf_counter()
    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError("stationary CUDA requires StationaryGradientPlan")
    selection: dict[str, typing.Any] = {
        "plan": plan,
        "functional": functional,
        "pbe": pbe,
        "iterations": iterations,
        "declare_primitive": declare_primitive,
        "primitive_shards": primitive_shards,
        "primitive_shard_width": primitive_shard_width,
        "include_reduction": include_reduction,
        "staged_point": staged_point,
        # Composite range/VV10 sources change layout and reduction semantics.
        # A semilocal-only cache entry cannot satisfy the complete endpoint.
        "include_external": include_external,
        "variational_r2scan": variational_r2scan,
        "variational_split_hybrid": variational_split_hybrid,
    }
    recipe = {
        "dependencies": source_hashes(
            "common",
            "integral",
            "tensor",
            "xc",
            "dft",
            "method",
            assets=STATIONARY_AOT_ASSETS,
        ),
        "precision": "FP64/strict/no-fmad",
        "product": "stationary-wrapper-cuda.v2",
        **selection,
        "plan": plan.to_payload(),
        "method_manifest": plan.method.to_payload(),
    }
    recipe_seconds = perf_counter() - started
    sources, work = cached_sources(
        cache,
        recipe,
        lambda: (emit_stationary_wrapper_cuda(**selection),),
        expected_units=1,
    )
    work["recipe_seconds"] = recipe_seconds
    return sources[0], work


def compile_stationary_cuda(
    primitive_source: typing.Any,
    *,
    functional: typing.Any = None,
    pbe: typing.Any = None,
    plan: typing.Any,
    iterations: typing.Any,
    compiler: typing.Any,
    cache: typing.Any,
    primitive_shard_width: int | None = None,
    cache_generated_sources: bool = True,
    include_external: bool = False,
) -> typing.Any:
    """Reuse semantic lowering, then compile/link with unchanged binary witnesses.

    A lazy integral-owned provider may return ``(source, work)`` after admission;
    its semantic cache bypasses emission without introducing method-to-integral
    dependencies. Explicit-source callers retain their exact source identity.
    Wrapper hits bypass Becke IR/AD. Neither cache overrides binary identities.
    External source slots retain the complete plan order when a separate
    authenticated native integral owner supplies range-exchange derivatives.
    """

    if not isinstance(compiler, CudaCompilerAdapter):
        raise TypeError("stationary CUDA requires an explicit CUDA compiler adapter")
    if os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get("NVCC_APPEND_FLAGS"):
        raise ValueError("stationary strict CUDA rejects NVCC flag overrides")

    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError("stationary CUDA requires StationaryGradientPlan")
    if type(cache_generated_sources) is not bool:
        raise TypeError("stationary source cache selection must be boolean")
    if type(include_external) is not bool:
        raise TypeError("stationary external source selection must be boolean")
    cache = Path(cache)
    source_cache = cache if cache_generated_sources else None
    primitive_work = None
    if callable(primitive_source):
        primitive_source, primitive_work = primitive_source()

    sharded = not isinstance(primitive_source, str)
    primitive_sources = (
        tuple(primitive_source) if sharded else (typing.cast("str", primitive_source),)
    )
    if not primitive_sources or any(
        not isinstance(source, str) or not source for source in primitive_sources
    ):
        raise ValueError("stationary CUDA requires nonempty primitive source")
    if sharded != (primitive_shard_width is not None):
        raise ValueError("stationary CUDA shard width must match primitive sources")
    wrapper_source, wrapper_work = cached_stationary_wrapper_cuda(
        cache=source_cache,
        functional=functional,
        pbe=pbe,
        plan=plan,
        iterations=iterations,
        primitive_shards=len(primitive_sources) if sharded else None,
        primitive_shard_width=primitive_shard_width,
        include_external=include_external,
    )
    recipe_seconds = wrapper_work["recipe_seconds"]
    binary_started = perf_counter()
    cache.mkdir(parents=True, exist_ok=True)
    wrapper_path = cache / (canonical_hash(wrapper_source) + ".stationary.cu")
    cache_source(wrapper_path, wrapper_source)

    header = asset_path("src/dft/stationary_gradient_cuda.cuh")
    include = f"-I{header.parents[1]}"
    primitive_headers = tuple(
        asset_path(name)
        for name in (
            "src/integrals/eri_geometry.hpp",
            "src/integrals/range_moments.hpp",
        )
    )
    wrapper_headers = tuple(
        asset_path(name)
        for name in (
            "src/dft/stationary_gradient_cuda.cuh",
            "src/dft/becke_scaled_policy.hpp",
            "src/dft/grid_task_view.cuh",
            "src/dft/xc_point.hpp",
            "src/dft/generated_point_ad.hpp",
            "src/dft/xc_point_mixed.hpp",
            "src/tensor/cuda_runtime.cuh",
            "src/runtime/bounded_workspace.hpp",
            "src/runtime/cuda_resources.cuh",
            "src/runtime/cuda_device_scope.hpp",
            "src/runtime/resource_cuda.cuh",
            "src/runtime/resource_ledger.hpp",
            "src/runtime/resource_usage.hpp",
            "src/runtime/residency_boundaries.hpp",
            "src/runtime/residency_observer.hpp",
            "src/tensor/cuda_error.hpp",
            "src/tensor/metrics.hpp",
            "src/runtime/allocation_measurement.hpp",
        )
    )
    primitives = []
    for source in primitive_sources:
        primitive_path = cache / (canonical_hash(source) + ".primitive.cu")
        cache_source(primitive_path, source)
        primitives.append(
            compile_cuda_object(
                compiler,
                cache,
                primitive_path,
                headers=primitive_headers,
                options=(
                    "--fmad=false",
                    "--expt-relaxed-constexpr",
                    include,
                    *_split_compile_options(),
                ),
            )
        )
    wrapper = compile_cuda_object(
        compiler,
        cache,
        wrapper_path,
        headers=wrapper_headers,
        options=("--fmad=false", "--expt-relaxed-constexpr", include),
    )
    artifact = link_cuda_objects(
        compiler,
        cache,
        (*primitives, wrapper),
        libraries=("cublas",),
    )
    return CudaArtifact(
        artifact.library,
        {
            **artifact.metadata,
            "source_cache": {
                "primitive": primitive_work,
                "wrapper": wrapper_work,
                "recipe_seconds": recipe_seconds,
                "binary_cache_seconds": perf_counter() - binary_started,
            },
        },
    )


def replay_stationary_cuda(
    primitive_source: typing.Any,
    *,
    functional: typing.Any = None,
    pbe: typing.Any = None,
    plan: typing.Any,
    iterations: typing.Any,
    target: typing.Any,
    cache: typing.Any,
    primitive_shard_width: int | None = None,
    cache_generated_sources: bool = True,
    include_external: bool = False,
) -> CudaArtifact | None:
    """Replay a previously compiled stationary CUDA runtime without probing NVCC.

    Validates the exact generated primitive/wrapper sources, header closure,
    target, flags, object hashes, and final linked binary SHA-256 without
    discovering or invoking ``nvcc``, ``ptxas``, ``gcc``, or a compiler cache.
    Returns ``None`` on a clean miss and raises ``ValueError`` fail-closed on
    integrity or identity mismatches.
    """
    if os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get("NVCC_APPEND_FLAGS"):
        raise ValueError("stationary strict CUDA rejects NVCC flag overrides")
    if not isinstance(plan, StationaryGradientPlan):
        raise TypeError("stationary CUDA requires StationaryGradientPlan")
    if type(cache_generated_sources) is not bool:
        raise TypeError("stationary source cache selection must be boolean")
    if type(include_external) is not bool:
        raise TypeError("stationary external source selection must be boolean")
    cache = Path(cache)
    if not cache.is_dir():
        return None
    source_cache = cache if cache_generated_sources else None
    primitive_work = None
    if callable(primitive_source):
        primitive_source, primitive_work = primitive_source()

    sharded = not isinstance(primitive_source, str)
    primitive_sources = (
        tuple(primitive_source) if sharded else (typing.cast("str", primitive_source),)
    )
    if not primitive_sources or any(
        not isinstance(source, str) or not source for source in primitive_sources
    ):
        raise ValueError("stationary CUDA requires nonempty primitive source")
    if sharded != (primitive_shard_width is not None):
        raise ValueError("stationary CUDA shard width must match primitive sources")
    wrapper_source, wrapper_work = cached_stationary_wrapper_cuda(
        cache=source_cache,
        functional=functional,
        pbe=pbe,
        plan=plan,
        iterations=iterations,
        primitive_shards=len(primitive_sources) if sharded else None,
        primitive_shard_width=primitive_shard_width,
        include_external=include_external,
    )
    recipe_seconds = wrapper_work["recipe_seconds"]
    binary_started = perf_counter()
    wrapper_path = cache / (canonical_hash(wrapper_source) + ".stationary.cu")
    if not wrapper_path.is_file():
        return None
    if wrapper_path.read_bytes() != wrapper_source.encode("utf-8"):
        raise ValueError("stationary wrapper source cache integrity failure")

    header = asset_path("src/dft/stationary_gradient_cuda.cuh")
    include = f"-I{header.parents[1]}"
    primitive_headers = tuple(
        asset_path(name)
        for name in (
            "src/integrals/eri_geometry.hpp",
            "src/integrals/range_moments.hpp",
        )
    )
    wrapper_headers = tuple(
        asset_path(name)
        for name in (
            "src/dft/stationary_gradient_cuda.cuh",
            "src/dft/becke_scaled_policy.hpp",
            "src/dft/grid_task_view.cuh",
            "src/dft/xc_point.hpp",
            "src/dft/generated_point_ad.hpp",
            "src/dft/xc_point_mixed.hpp",
            "src/tensor/cuda_runtime.cuh",
            "src/runtime/bounded_workspace.hpp",
            "src/runtime/cuda_resources.cuh",
            "src/runtime/cuda_device_scope.hpp",
            "src/runtime/resource_cuda.cuh",
            "src/runtime/resource_ledger.hpp",
            "src/runtime/resource_usage.hpp",
            "src/runtime/residency_boundaries.hpp",
            "src/runtime/residency_observer.hpp",
            "src/tensor/cuda_error.hpp",
            "src/tensor/metrics.hpp",
            "src/runtime/allocation_measurement.hpp",
        )
    )
    primitives = []
    for source in primitive_sources:
        primitive_path = cache / (canonical_hash(source) + ".primitive.cu")
        if not primitive_path.is_file():
            return None
        if primitive_path.read_bytes() != source.encode("utf-8"):
            raise ValueError("stationary primitive source cache integrity failure")
        replayed = replay_cuda_object(
            cache,
            primitive_path,
            target=target,
            headers=primitive_headers,
            options=(
                "--fmad=false",
                "--expt-relaxed-constexpr",
                include,
                *_split_compile_options(),
            ),
        )
        if replayed is None:
            return None
        primitives.append(replayed)
    wrapper = replay_cuda_object(
        cache,
        wrapper_path,
        target=target,
        headers=wrapper_headers,
        options=("--fmad=false", "--expt-relaxed-constexpr", include),
    )
    if wrapper is None:
        return None
    artifact = replay_linked_cuda_runtime(
        cache,
        (*primitives, wrapper),
        target=target,
        libraries=("cublas",),
    )
    if artifact is None:
        return None
    return CudaArtifact(
        artifact.library,
        {
            **artifact.metadata,
            "source_cache": {
                "primitive": primitive_work,
                "wrapper": wrapper_work,
                "recipe_seconds": recipe_seconds,
                "binary_cache_seconds": perf_counter() - binary_started,
            },
        },
    )
