"""Emit the bounded full-range ERI mixed jet used by the dense frozen sweep."""

from functools import cache
from itertools import product

from .expr import Graph
from .factorized_matrix import (
    _coulomb_source,
    _pair_source,
    _prefactor_source,
    _product_source,
)
from .factorized_second import _jet_function
from .shell_spec import cartesian_components


def _separable_product_source(
    name: str, dimensions: tuple[int, ...], *, signed: bool = False
) -> str:
    """Compose ordered mixed fields in factors with disjoint coordinate support."""
    graph = Graph()
    names = tuple(f"factor_{index}" for index in range(len(dimensions)))
    factors = tuple(graph.variable(name) for name in names)
    value = factors[0]
    for factor in factors[1:]:
        value *= factor
    weights = tuple(graph.differentiate(value, factor) for factor in factors)
    variables = {name: f"{name}.value" for name in names}
    roots = [value, *weights]
    targets = ["value", *(f"weight_{i}" for i in range(len(dimensions)))]
    for left, right in product(range(len(dimensions)), repeat=2):
        if left != right:
            roots.append(graph.differentiate(weights[left], factors[right]))
            targets.append(f"weight_{left}_{right}")
    weights_code = _jet_function(graph, tuple(roots), variables, tuple(targets))
    # Emit the chain rule after pruning structurally absent incidences. Ordered
    # cross fields are evaluated independently, with no transpose copy.
    scale = "sign*" if signed else ""
    width = sum(dimensions)
    operations = [f"sum.value+={scale}value;"]
    for left, left_size in enumerate(dimensions):
        row = sum(dimensions[:left])
        operations.append(f"""for (unsigned i=0; i<{left_size}; ++i) {{
    sum.gradient[{row}+i]+={scale}(weight_{left}*{names[left]}.gradient[i]);
    for (unsigned j=0; j<{left_size}; ++j)
      sum.matrix[{width}*({row}+i)+{row}+j]+={scale}(weight_{left}*{names[left]}.matrix[{left_size}*i+j]);""")
        for right, right_size in enumerate(dimensions):
            if right == left:
                continue
            column = sum(dimensions[:right])
            operations.append(f"""    const double cross_{right}=weight_{left}_{right}*{names[left]}.gradient[i];
    for (unsigned j=0; j<{right_size}; ++j)
      sum.matrix[{width}*({row}+i)+{column}+j]+={scale}(cross_{right}*{names[right]}.gradient[j]);""")
        operations.append("  }")
    signature = ", ".join(
        f"const Jet<{dimension}>& {factor}"
        for dimension, factor in zip(dimensions, names, strict=True)
    )
    sign = ", double sign" if signed else ""
    qualifier = "GQC_MULTI_RIGHT_INLINE" if signed else "GQC_MULTI_RIGHT"
    return f"""
{qualifier} void {name}(Jet<{width}>& sum, {signature}{sign}) {{
  double {", ".join(targets)};
  {{ {weights_code} }}
  {chr(10).join(operations)}
}}
"""


@cache
def emit_factorized_multi_right(*, backend: str) -> str:
    """Emit value, 12 left partials and a 12-row block per incident right axis.

    Each right mask selects all mathematical slots of one non-anchor atom.
    Hermite coefficients use the AB and CD displacements by axis, and Coulomb
    states use P-Q. This nine-coordinate basis is internal to the producer.
    Both legs are lifted through their constant incidences before publication.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("multi-right backend must be cpu or cuda")
    qualifier = "static" if backend == "cpu" else "__device__ __noinline__"
    inline = "static inline" if backend == "cpu" else "__device__ __forceinline__"
    components = ",".join(
        "{"
        + ",".join(
            "{" + ",".join(str(component.count(axis)) for axis in "xyz") + "}"
            for component in cartesian_components(angular)
        )
        + "}"
        for angular in range(3)
    )
    return (
        '#include "integrals/eri_geometry.hpp"\n#include <cmath>\n'
        f"#define GQC_MULTI_RIGHT {qualifier}\n"
        f"#define GQC_MULTI_RIGHT_INLINE {inline}\n"
        "namespace generativeqc::scf::factorized_multi_right {\n"
        "template<unsigned Dimension> struct Jet { double value, gradient[Dimension], matrix[Dimension*Dimension]; };\n"
        "struct Geometry { double inverse_two_p, inverse_two_q, rho; double difference[3], shifts[4][3], product_scales[4], decay[4][3]; double prefactor, boys[11]; };\n"
        + _pair_source(relative=True)
        + _coulomb_source(
            maximum_order=8,
            qualifier="GQC_MULTI_RIGHT",
            output_reference=True,
            dispatcher_qualifier="GQC_MULTI_RIGHT_INLINE",
        )
        + _prefactor_source(relative=True)
        + _product_source(prefactor=True)
        + _separable_product_source("add_pair", (1, 1), signed=True)
        + _separable_product_source("add_hermite", (2, 2, 2, 3))
        + """
// Three constant bins and at most eight higher bins across the three axes.
// CUDA stores this address-taken state in the radial row's shared workspace.
struct PrimitiveWorkspace { Geometry geometry; Jet<2> coefficients[11]; };

GQC_MULTI_RIGHT bool accumulate(const unsigned* angular, unsigned component,
    const double* exponents, const double* centers, PrimitiveWorkspace& workspace,
    Jet<9>& result, double* separation) {
  constexpr unsigned powers[3][6][3]={"""
        + components
        + r"""};
  unsigned quantums[4][3]{}, degree=0;
  bool sp=true;
  for (unsigned center=4; center-- > 0;) {
    const auto order=angular[center];
    if (order>2) return false;
    sp=sp && order<=1;
    degree+=order;
    const auto count=(order+1)*(order+2)/2;
    const auto selected=component%count;
    component/=count;
    for (unsigned axis=0; axis<3; ++axis) quantums[center][axis]=powers[order][selected][axis];
  }
  if (component) return false;
  auto& geometry=workspace.geometry;
  // The binder assigns every geometry field and all moments through degree+2.
  constexpr auto full=generativeqc::integrals::CoulombRange::Full;
  using generativeqc::integrals::make_eri_geometry;
  const bool valid=sp ? make_eri_geometry<Geometry,10,0,true>(exponents,centers,degree+2,full,0,geometry)
                      : make_eri_geometry<Geometry,10>(exponents,centers,degree+2,full,0,geometry);
  if (!valid) return false;
  auto* coefficients=workspace.coefficients;
  unsigned orders[3], offsets[3], next=0;
  for (unsigned axis=0; axis<3; ++axis) {
    Jet<1> ab[5], cd[5];
    if (!pair_coefficients(quantums[0][axis],quantums[1][axis],geometry.inverse_two_p,
        geometry.shifts[0][axis],geometry.shifts[1][axis],geometry.product_scales[0],geometry.product_scales[1],ab) ||
        !pair_coefficients(quantums[2][axis],quantums[3][axis],geometry.inverse_two_q,
        geometry.shifts[2][axis],geometry.shifts[3][axis],geometry.product_scales[2],geometry.product_scales[3],cd))
      return false;
    const unsigned left=quantums[0][axis]+quantums[1][axis];
    const unsigned right=quantums[2][axis]+quantums[3][axis];
    orders[axis]=left+right;
    offsets[axis]=next;
    for (unsigned i=0; i<=orders[axis]; ++i) coefficients[next+i]={};
    for (unsigned i=0; i<=left; ++i)
      for (unsigned j=0; j<=right; ++j) {
        add_pair(coefficients[next+i+j],ab[i],cd[j],j%2 ? -1 : 1);
      }
    next+=orders[axis]+1;
  }
  result={};
  for (unsigned x=0; x<=orders[0]; ++x)
    for (unsigned y=0; y<=orders[1]; ++y)
      for (unsigned z=0; z<=orders[2]; ++z) {
        Jet<3> coulomb;
        coulomb_state(x,y,z,geometry,coulomb);
        add_hermite(result,coefficients[x],coefficients[offsets[1]+y],
            coefficients[offsets[2]+z],coulomb);
      }
  apply_prefactor(gaussian_prefactor(geometry),result);
  for (unsigned slot=0; slot<4; ++slot)
    separation[slot]=(slot<2 ? 1 : -1)*geometry.product_scales[slot];
  return true;
}

GQC_MULTI_RIGHT bool publish(const Jet<9>& result, const double* separation,
    const unsigned* masks, unsigned right_atoms, double* output) {
  output[0]=result.value;
  for (unsigned slot=0; slot<4; ++slot) {
    const double sign=slot%2 ? -1 : 1;
    for (unsigned axis=0; axis<3; ++axis)
      output[1+3*slot+axis]=sign*result.gradient[2*axis+slot/2]+separation[slot]*result.gradient[6+axis];
  }
  for (unsigned right=0; right<right_atoms; ++right) {
    const auto mask=masks[right];
    int pair[2]{};
    double diff=0;
    for (unsigned slot=0; slot<4; ++slot) if (mask&(1u<<slot)) {
      pair[slot/2]+=slot%2 ? -1 : 1;
      diff+=separation[slot];
    }
    for (unsigned axis=0; axis<3; ++axis) {
      const auto contract=[&](unsigned row) {
        return result.matrix[9*row+2*axis]*pair[0]+
            result.matrix[9*row+2*axis+1]*pair[1]+result.matrix[9*row+6+axis]*diff;
      };
      auto* lane=output+13+12*(3*right+axis);
      for (unsigned left_axis=0; left_axis<3; ++left_axis) {
        const double ab=contract(2*left_axis), cd=contract(2*left_axis+1);
        const double pq=contract(6+left_axis);
        lane[left_axis]=ab+separation[0]*pq;
        lane[3+left_axis]=-ab+separation[1]*pq;
        lane[6+left_axis]=cd+separation[2]*pq;
        lane[9+left_axis]=-cd+separation[3]*pq;
      }
    }
  }
  for (unsigned field=0; field<13+36*right_atoms; ++field)
    if (!std::isfinite(output[field])) return false;
  return true;
}
"""
        + (
            r"""
static bool primitive(const unsigned* angular, unsigned component,
    const double* exponents, const double* centers, const unsigned* masks,
    unsigned right_atoms, double* output) {
  PrimitiveWorkspace workspace;
  Jet<9> result;
  double separation[4];
  return right_atoms && right_atoms<=3 &&
      accumulate(angular,component,exponents,centers,workspace,result,separation) &&
      publish(result,separation,masks,right_atoms,output);
}
"""
            if backend == "cpu"
            else ""
        )
        + """}
#undef GQC_MULTI_RIGHT
#undef GQC_MULTI_RIGHT_INLINE
"""
    )


def emit_factorized_multi_right_resident() -> str:
    """Stream radial rows into the original chunk sums, then merge chunks in order."""
    return (
        emit_factorized_multi_right(backend="cuda")
        + r"""
#include "dft/factorized_hessian_integral.hpp"
#include <cuda_runtime.h>
#include <new>

namespace generativeqc::dft::hessian_aot {
namespace {
namespace mixed = generativeqc::scf::factorized_multi_right;
constexpr unsigned mixed_threads=32, mixed_producers=16;
struct MixedFields { double values[mixed_right_fields(3)]; };
// One producer owns each row. Its coefficients and geometry die before the
// same shared bytes hold the published fields for the radial fold.
union MixedRow { mixed::PrimitiveWorkspace workspace; MixedFields fields; };

__global__ __launch_bounds__(mixed_threads,16) void factorized_multi_right_kernel(
    const FactorizedMixedSource* sources,
    size_t source_count, size_t components, const double* records, double* output,
    unsigned radial_tile, int* status) {
  constexpr unsigned threads=mixed_threads, producers=mixed_producers;
  constexpr unsigned maximum_fields=mixed_right_fields(3);
  constexpr unsigned fields_per_thread=(maximum_fields+threads-1)/threads;
  __shared__ MixedRow rows[producers];
  __shared__ mixed::Jet<9> jets[producers];
  if (__syncthreads_or(threadIdx.x==0 && atomicAdd(status,0))) return;
  for (size_t index=blockIdx.x; index<components; index+=gridDim.x) {
    size_t lo=0, hi=source_count;
    while (lo<hi) {
      const auto mid=lo+(hi-lo)/2;
      if (index<sources[mid].component_end) hi=mid;
      else lo=mid+1;
    }
    const auto& source=sources[lo];
    const auto component=static_cast<unsigned>(index-source.component_begin);
    const auto fields=mixed_right_fields(source.right_atoms);
    double total[fields_per_thread]{};
    for (size_t begin=0; begin<source.radials;) {
      const auto remaining=source.radials-begin;
      const auto chunk=remaining<radial_tile ? remaining : radial_tile;
      double partial[fields_per_thread]{};
      for (size_t step=0; step<chunk; step+=producers) {
        const auto active=chunk-step<producers ? chunk-step : producers;
        bool valid=true;
        if (threadIdx.x<active) {
          const auto* record=records+source.records+5*(begin+step+threadIdx.x);
          auto& row=rows[threadIdx.x];
          auto& jet=jets[threadIdx.x];
          double separation[4];
          auto* workspace=::new (&row.workspace) mixed::PrimitiveWorkspace;
          valid=source.right_atoms && source.right_atoms<=3 && mixed::accumulate(
              source.angular,component,record,source.coordinates,*workspace,jet,separation);
          if (valid) {
            auto* published=::new (&row.fields) MixedFields;
            valid=mixed::publish(jet,separation,source.masks,source.right_atoms,published->values);
            if (valid)
              for (unsigned field=0; field<fields; ++field) published->values[field]*=record[4];
          }
        }
        if (__syncthreads_or(!valid)) {
          if (threadIdx.x==0) atomicExch(status,1);
          return;
        }
        #pragma unroll
        for (unsigned i=0; i<fields_per_thread; ++i) {
          const auto field=threadIdx.x+i*threads;
          if (field<fields)
            for (unsigned row=0; row<active; ++row) partial[i]+=rows[row].fields.values[field];
        }
        __syncthreads();
      }
      #pragma unroll
      for (unsigned i=0; i<fields_per_thread; ++i) total[i]+=partial[i];
      begin+=chunk;
    }
    const auto stride=source.component_end-source.component_begin;
    #pragma unroll
    for (unsigned i=0; i<fields_per_thread; ++i) {
      const auto field=threadIdx.x+i*threads;
      if (field>=fields) continue;
      const auto value=total[i];
      if (!std::isfinite(value)) atomicExch(status,2);
      output[source.output+field*stride+component]=value;
    }
  }
}
}
int launch_factorized_multi_right(const FactorizedMixedSource* sources, size_t source_count,
    size_t components, const double* records, double* output, unsigned radial_tile, int* status,
    cudaStream_t stream) noexcept {
  if (!sources || !source_count || !components || !records || !output ||
      !radial_tile || radial_tile>64 || !status) return static_cast<int>(cudaErrorInvalidValue);
  const auto blocks=static_cast<unsigned>(components<65535 ? components : 65535);
  factorized_multi_right_kernel<<<blocks,mixed_threads,0,stream>>>(
      sources,source_count,components,records,output,radial_tile,status);
  return static_cast<int>(cudaGetLastError());
}
}
"""
    )
