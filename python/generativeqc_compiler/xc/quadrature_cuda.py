"""Bounded CUDA molecular quadrature, using the existing Becke scalar graph.

Geometry distances are produced once, and point-center distances once per tile.
Each (point, atom) worker accumulates logs in reference pair order without a
point-by-atom-by-atom tensor or atom-count-dependent thread-local storage.
Native code owns allocations, quadrature rule inputs, launches and downloads.
"""

from generativeqc_compiler.integral.quadrature import rational_radial_roots
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

from .grid_response_ir import grid_response_program

_LAYOUT = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace generativeqc::generated::quadrature {
inline size_t product(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b)
    throw std::overflow_error("CUDA quadrature size overflow");
  return a * b;
}
inline size_t sum(size_t a, size_t b) {
  if (a > std::numeric_limits<size_t>::max() - b)
    throw std::overflow_error("CUDA quadrature size overflow");
  return a + b;
}
struct Layout {
  size_t atoms, points, tile, radial_nodes, radial_weights, polar_nodes, polar_weights;
  size_t radial, polar, azimuth, geometry, distances, logs, xyz, weights;
  size_t doubles, device_bytes;
};
// At most five contiguous radial bands share three angular rules. Keeping
// this bounded descriptor by value avoids any point-sized host index table.
struct PrunedShells {
  size_t bands{}, points_per_atom{};
  size_t radial_begin[5]{}, point_begin[6]{};
  size_t polar_count[5]{}, azimuth_count[5]{};
  size_t polar_offset[5]{}, azimuth_offset[5]{};
};
struct PrunedPoint {
  size_t owner, radial, polar, azimuth;
};
#if defined(__CUDACC__)
__host__ __device__
#endif
inline PrunedPoint decode_pruned_point(size_t index, const PrunedShells& shells) {
  const size_t owner = index / shells.points_per_atom;
  const size_t local = index % shells.points_per_atom;
  size_t band = 0;
  while (band + 1 < shells.bands && local >= shells.point_begin[band + 1]) ++band;
  const size_t angular = shells.polar_count[band] * shells.azimuth_count[band];
  const size_t offset = local - shells.point_begin[band];
  const size_t radial = shells.radial_begin[band] + offset / angular;
  const size_t direction = offset % angular;
  return {owner, radial, shells.polar_offset[band] + direction / shells.azimuth_count[band],
          shells.azimuth_offset[band] + direction % shells.azimuth_count[band]};
}
// 4096 points bounds launch overhead and O(tile * atoms) scratch. Rule
// extents are totals across the *distinct* angular rules, not grid points.
inline Layout layout(size_t atoms, size_t points, size_t radial_order,
                     size_t polar_entries, size_t azimuth_entries) {
  if (!atoms || !points || atoms > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("invalid CUDA quadrature shape");
  Layout l{};
  l.atoms = atoms;
  l.points = points;
  l.tile = std::min(points, size_t{4096});
  l.radial_nodes = product(4, atoms); // xyz centers plus resolved radii
  l.radial_weights = sum(l.radial_nodes, radial_order);
  l.polar_nodes = sum(l.radial_weights, radial_order);
  l.polar_weights = sum(l.polar_nodes, polar_entries);
  l.radial = sum(l.polar_weights, polar_entries);
  l.polar = sum(l.radial, product(product(2, radial_order), atoms));
  l.azimuth = sum(l.polar, product(3, polar_entries));
  l.geometry = sum(l.azimuth, product(3, azimuth_entries));
  l.distances = sum(l.geometry, product(atoms, atoms));
  l.logs = sum(l.distances, product(l.tile, atoms));
  l.xyz = sum(l.logs, product(l.tile, atoms));
  l.weights = sum(l.xyz, product(3, l.tile));
  l.doubles = sum(l.weights, l.tile);
  l.device_bytes = sum(product(l.doubles, sizeof(double)), sizeof(int));
  // Preflight export indexing too, before any CUDA operation/allocation.
  (void)product(points, 3 * sizeof(double));
  return l;
}
inline unsigned blocks(size_t count) {
  return static_cast<unsigned>(std::min(size_t{65535}, 1 + (count - 1) / 128));
}
// Backend-neutral launch dimensions also support host-only shape validation.
inline std::pair<unsigned, unsigned> atom_point_blocks(size_t points, size_t atoms) {
  if (!points || !atoms) throw std::invalid_argument("empty atom-point launch");
  const unsigned x = blocks(points);
  const size_t y_cap = std::max(size_t{1}, size_t{65535} / x);
  return {x, static_cast<unsigned>(std::min(atoms, y_cap))};
}
} // namespace generativeqc::generated::quadrature

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cmath>
namespace generativeqc::generated::quadrature {
// Keep the atom coordinate in grid.y instead of recovering atom/point from a
// flattened runtime divisor in every lane. Cap the total block count at the
// historical 65535 while allowing oversized atom sets to grid-stride in y.
inline dim3 atom_point_grid(size_t points, size_t atoms) {
  const auto shape = atom_point_blocks(points, atoms);
  return dim3(shape.first, shape.second);
}
"""

_KERNELS = r"""
__device__ inline double distance(const double* a, const double* b) {
  const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  const double r2 = dx * dx + dy * dy + dz * dz;
  // Fast Euclidean norm in the overflow/underflow-safe band avoids two nested
  // hypot() calls while preserving exact scaled-norm semantics at extremes.
  if (r2 > 1e-200 && r2 < 1e200) return sqrt(r2);
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  return norm3d(dx, dy, dz);
#else
  return hypot(hypot(dx, dy), dz);
#endif
}
// Compute each unordered center distance once, then retain its reciprocal for
// the point-heavy Becke partition. Zero is the exact coincident/tolerance
// sentinel. A negative entry retains the physical separation only when its
// reciprocal overflows; that rare path keeps the original quotient.
__global__ void geometry_kernel(const double* centers, size_t na, double tolerance,
                                double* inverse_separation) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < na * na;
       i += size_t(blockDim.x) * gridDim.x) {
    const size_t a = i / na, b = i % na;
    if (b > a) continue;
    const double separation = distance(centers + 3 * a, centers + 3 * b);
    const double inverse = separation > tolerance ? 1.0 / separation : 0.0;
    const double retained = isfinite(inverse) ? inverse : -separation;
    inverse_separation[a * na + b] = inverse_separation[b * na + a] = retained;
  }
}
// The radial transform depends only on (atom, radial rule entry), while every
// transformed pair is replicated over all polar/azimuth points. Evaluate the
// exact historical arithmetic once per pair and retain both r and wr.
__global__ void radial_kernel(size_t na, size_t nr, const double* radii,
                              const double* rn, const double* rw, double* radial) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < na * nr;
       i += size_t(blockDim.x) * gridDim.x) {
    const size_t owner = i / nr, radial_index = i % nr;
@RADIAL_AD@
  }
}
// Angular factors depend only on the fixed quadrature rules, not on atoms or
// radial shells. Build them once on device so every molecular point reuses the
// same device-math sqrt/sin/cos results instead of recomputing them.
__global__ void polar_kernel(size_t nz, const double* zn, const double* zw, double* polar) {
  for (size_t z = size_t(blockIdx.x) * blockDim.x + threadIdx.x; z < nz;
       z += size_t(blockDim.x) * gridDim.x) {
    polar[3 * z] = sqrt(fmax(0.0, 1.0 - zn[z] * zn[z]));
    polar[3 * z + 1] = zn[z];
    polar[3 * z + 2] = zw[z];
  }
}
__global__ void azimuth_kernel(size_t nphi, double* azimuth) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  const double step = 2.0 * pi / nphi;
  for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x; p < nphi;
       p += size_t(blockDim.x) * gridDim.x) {
    const double phi = step * p;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    double s = 0.0, c = 0.0;
    sincos(phi, &s, &c);
    azimuth[3 * p] = c;
    azimuth[3 * p + 1] = s;
#else
    azimuth[3 * p] = cos(phi);
    azimuth[3 * p + 1] = sin(phi);
#endif
    azimuth[3 * p + 2] = step;
  }
}
// Atom/radial/polar/azimuth order is the public derivative-export contract.
__global__ void points_kernel(size_t begin, size_t count, size_t nr, size_t nz, size_t nphi,
                              const double* centers, const double* radial, const double* polar,
                              const double* azimuth, double* xyz, double* weights) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(blockDim.x) * gridDim.x) {
    size_t index = begin + i;
    const size_t phi_index = index % nphi;
    index /= nphi;
    const size_t z = index % nz;
    index /= nz;
    const size_t radial_index = index % nr, owner = index / nr;
    const double* pr = radial + 2 * (owner * nr + radial_index);
    const double r = pr[0], wr = pr[1];
    const double* pz = polar + 3 * z;
    const double* pp = azimuth + 3 * phi_index;
    xyz[3*i] = centers[3*owner] + r * pz[0] * pp[0];
    xyz[3*i+1] = centers[3*owner+1] + r * pz[0] * pp[1];
    xyz[3*i+2] = centers[3*owner+2] + r * pz[1];
    weights[i] = wr * pz[2] * pp[2];
  }
}
// The same radial and angular arithmetic, with a bounded shell decoder rather
// than the rectangular v1/v2 index map. Every retained shell is a complete
// Gauss-Legendre/trapezoidal rule, not a subset with inherited dense weights.
__global__ void pruned_points_kernel(size_t begin, size_t count, size_t nr, PrunedShells shells,
                                     const double* centers, const double* radial,
                                     const double* polar, const double* azimuth,
                                     double* xyz, double* weights) {
  for (size_t point = size_t(blockIdx.x) * blockDim.x + threadIdx.x; point < count;
       point += size_t(blockDim.x) * gridDim.x) {
    const auto index = decode_pruned_point(begin + point, shells);
    const double* pr = radial + 2 * (index.owner * nr + index.radial);
    const double* pz = polar + 3 * index.polar;
    const double* pp = azimuth + 3 * index.azimuth;
    const double r = pr[0], wr = pr[1];
    xyz[3 * point] = centers[3 * index.owner] + r * pz[0] * pp[0];
    xyz[3 * point + 1] = centers[3 * index.owner + 1] + r * pz[0] * pp[1];
    xyz[3 * point + 2] = centers[3 * index.owner + 2] + r * pz[1];
    weights[point] = wr * pz[2] * pp[2];
  }
}
// Element-local rules are immutable input tables. This kernel owns molecular
// translation and explicit atom provenance for nonuniform atomic quadratures.
__global__ void atomic_points_kernel(size_t begin, size_t count, size_t atoms,
    const uint64_t* offsets, const uint64_t* rule_offsets, const double* rules,
    const double* centers, double* xyz, double* weights) {
  for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
       p += size_t(blockDim.x) * gridDim.x) {
    const size_t index = begin + p;
    size_t low = 0, high = atoms;
    while (low + 1 < high) {
      const size_t middle = (low + high) / 2;
      if (index < offsets[middle]) high = middle; else low = middle;
    }
    const size_t rule = rule_offsets[low] + index - offsets[low];
    for (size_t axis = 0; axis < 3; ++axis)
      xyz[3 * p + axis] = centers[3 * low + axis] + rules[4 * rule + axis];
    weights[p] = rules[4 * rule + 3];
  }
}
// Atom-major 2-D launch keeps adjacent point lanes coalesced without runtime
// quotient/remainder recovery for every point-center visit.
__global__ void distances_kernel(size_t count, size_t na, const double* xyz,
                                 const double* centers, double* distances) {
  for (size_t a = blockIdx.y; a < na; a += gridDim.y) {
    const double center_a[3]{centers[3 * a], centers[3 * a + 1], centers[3 * a + 2]};
    double* dist_row = distances + a * count;
    for (size_t point = size_t(blockIdx.x) * blockDim.x + threadIdx.x; point < count;
         point += size_t(blockDim.x) * gridDim.x)
      dist_row[point] = distance(xyz + 3 * point, center_a);
  }
}
template <unsigned Iterations>
__global__ void partition_kernel(size_t count, size_t na, const double* distances,
                                 const double* inverse_separation, double* logs,
                                 const double* adjustments) {
  for (size_t a = blockIdx.y; a < na; a += gridDim.y) {
    const double* inv_row = inverse_separation + a * na;
    const double* adj_row = adjustments ? adjustments + a * na : nullptr;
    const double* dist_a_row = distances + a * count;
    double* log_row = logs + a * count;
    for (size_t point = size_t(blockIdx.x) * blockDim.x + threadIdx.x; point < count;
         point += size_t(blockDim.x) * gridDim.x) {
      const double dist_a = dist_a_row[point];
      double value = 0.0;
      double prod = 1.0;
      // Accumulate pair factors in [1e-150, 1.0] via multiplication and flush
      // log(prod) only when prod < 1e-150 (or at loop end), cutting O(na) log()
      // calls per (atom, point) down to O(1) while preventing any underflow
      // (prod >= 1e-150 and factor > 1e-150 => prod * factor > 1e-300 >> DBL_MIN).
      // b<a contributions precede b>a, as in the scalar triangular pair loop.
      for (size_t b = 0; b < a; ++b) {
        const double inverse = inv_row[b];
        double coordinate = 0.0;
        if (inverse > 0.0) {
          coordinate = (dist_a - distances[b * count + point]) * inverse;
        } else if (inverse < 0.0) {
          // Do not turn 0*infinity into a clipped endpoint for equidistant points.
          coordinate = (dist_a - distances[b * count + point]) / (-inverse);
        }
        double mu = fmin(1.0, fmax(-1.0, coordinate));
        if (adj_row && inverse != 0.0)
          mu += adj_row[b] * (1.0 - mu * mu);
        const double pair = fmin(1.0, fmax(0.0, becke<Iterations>(mu)));
        if (pair <= 1e-150) {
          value += log(pair);
          if (!isfinite(value)) break;
        } else {
          prod *= pair;
          if (prod < 1e-150) {
            value += log(prod);
            prod = 1.0;
          }
        }
      }
      if (isfinite(value)) {
        for (size_t b = a + 1; b < na; ++b) {
          // inverse_separation is symmetric, so inv_row[b] == inverse_separation[b * na + a].
          // adjustments is antisymmetric and must keep hi=b, lo=a orientation.
          const double inverse = inv_row[b];
          double coordinate = 0.0;
          if (inverse > 0.0) {
            coordinate = (distances[b * count + point] - dist_a) * inverse;
          } else if (inverse < 0.0) {
            coordinate = (distances[b * count + point] - dist_a) / (-inverse);
          }
          double mu = fmin(1.0, fmax(-1.0, coordinate));
          if (adjustments && inverse != 0.0)
            mu += adjustments[b * na + a] * (1.0 - mu * mu);
          const double pair = fmin(1.0, fmax(0.0, becke<Iterations>(mu)));
          const double factor = 1.0 - pair;
          if (factor <= 1e-150) {
            value += log1p(-pair);
            if (!isfinite(value)) break;
          } else {
            prod *= factor;
            if (prod < 1e-150) {
              value += log(prod);
              prod = 1.0;
            }
          }
        }
      }
      if (isfinite(value) && prod < 1.0) value += log(prod);
      log_row[point] = value;
    }
  }
}
__global__ void normalize_kernel(size_t begin, size_t count, size_t per_atom, size_t na,
                                 const double* logs, double* weights, int* invalid,
                                 const uint64_t* atom_offsets = nullptr) {
  for (size_t p = size_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
       p += size_t(blockDim.x) * gridDim.x) {
    size_t owner = 0;
    if (atom_offsets) {
      size_t high = na;
      while (owner + 1 < high) {
        const size_t middle = (owner + high) / 2;
        if (begin + p < atom_offsets[middle]) high = middle; else owner = middle;
      }
    } else owner = (begin + p) / per_atom;
    double maximum = -INFINITY;
    for (size_t a = 0; a < na; ++a) maximum = fmax(maximum, logs[a * count + p]);
    double total = 0.0, owner_term = 0.0;
    for (size_t a = 0; a < na; ++a) {
      const double term = exp(logs[a * count + p] - maximum);
      total += term;
      if (a == owner) owner_term = term;
    }
    const double weight = weights[p] * (owner_term / total);
    if (!(total > 0.0) || !isfinite(total) || !isfinite(weight)) atomicExch(invalid, 1);
    weights[p] = weight;
  }
}
inline void launch_partition(unsigned iterations, size_t count, size_t na,
                             const double* distances, const double* inverse_separation,
                             double* logs, cudaStream_t stream, const double* adjustments = nullptr) {
  switch (iterations) {
@PARTITION_CASES@
    default: throw std::invalid_argument("unsupported Becke iteration count");
  }
}
} // namespace generativeqc::generated::quadrature
#endif
"""


def emit_quadrature_cuda() -> str:
    """Emit shape accounting and kernels from the existing scalar Becke IR."""
    lines = [
        _LAYOUT,
        "template <unsigned Iterations> __device__ double becke(double mu);",
    ]
    cases = []
    for iterations in range(1, 6):
        program = grid_response_program("becke", iterations)
        emitter = ScalarCEmitter(program.graph, {"mu": "mu"})
        emitter.emit((program.roots[0],))
        lines.extend(
            [
                f"// Becke graph: {program.identity}",
                f"template <> __device__ inline double becke<{iterations}>(double mu) {{",
                *emitter.lines,
                f"return {emitter.reference(program.roots[0])};",
                "}",
            ]
        )
        cases.append(
            f"    case {iterations}: partition_kernel<{iterations}><<<atom_point_grid(count, na), 128, 0, stream>>>"
            "(count, na, distances, inverse_separation, logs, adjustments); break;"
        )
    graph, roots = rational_radial_roots()
    emitter = ScalarCEmitter(
        graph,
        {
            "node": "rn[radial_index]",
            "scale": "radii[owner]",
            "weight": "rw[radial_index]",
        },
    )
    emitter.emit(roots)
    radial_lines = emitter.lines + [
        f"    radial[2 * i] = {emitter.reference(roots[0])};",
        f"    radial[2 * i + 1] = {emitter.reference(roots[1])};",
    ]
    lines.append(
        _KERNELS.replace("@PARTITION_CASES@", "\n".join(cases)).replace(
            "@RADIAL_AD@", "\n".join(radial_lines)
        )
    )
    return "\n".join(lines)
