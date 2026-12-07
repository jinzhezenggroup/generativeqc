"""Host admission and execution of generated compact batching (no GPU probe).

The CPU CUDA-block simulator executes the actual shared-memory density/Vxc and
ordered-scatter bodies. Independent scalar bilinears check maps, compact tails,
spin/jet strides and overlapping output ownership. This is not GPU qualification.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from _cuda_rounding_support import DIRECTED_ROUNDING_HOST
from generativeqc_compiler.dft.ao_cuda import _NATIVE_XC_CONTRACTION_KERNELS
from generativeqc_compiler.dft.feature_policy import emit_feature_policy
from generativeqc_compiler.dft.xc_contraction_cuda import (
    DEFAULT_XC_MATRIX_SCHEDULE,
    _emit_occupied_features,
    _emit_panels,
    _emit_tiled,
)
from generativeqc_compiler.dft.xc_point_batch_cuda import (
    emit_native_xc_point_batch_plan,
)
from generativeqc_compiler.dft.xc_tile_batch_cuda import emit_native_xc_tile_batches

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def definition(source: str, signature: str) -> str:
    """Extract one emitter definition so the tested arithmetic is not copied."""
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def compact_types() -> str:
    """Use the actual public offsets/arena metadata in standalone native probes."""
    source = (ROOT / "src/dft/cuda_xc.hpp").read_text()
    tile = (ROOT / "src/dft/cuda_xc_tile.hpp").read_text()
    return (
        definition(tile, "struct CudaXcCompactTile {")
        + ";\n"
        + "\n".join(
            definition(source, f"struct {name} {{") + ";"
            for name in (
                "CudaXcPointBatchPlan",
                "CudaXcOccupiedDensity",
            )
        )
    )


def test_compact_admission_charges_every_slot_and_preserves_fallback(
    tmp_path: Path,
    native_cxx: NativeCxx,
) -> None:
    """Peak panels, local matrices and all descriptors share the same byte cap."""
    source = tmp_path / "compact-plan.cpp"
    source.write_text(
        _PLAN_HEADER + compact_types() + emit_native_xc_point_batch_plan() + _PLAN_MAIN
    )
    binary = tmp_path / "compact-plan"
    native_cxx.build_executable([source], binary, compile_args=("-std=c++17", "-O2"))
    subprocess.run([str(binary)], check=True, timeout=30)


def test_emitted_compact_arithmetic_matches_independent_bilinears(
    tmp_path: Path,
    native_cxx: NativeCxx,
) -> None:
    """Run the real generated bodies with CPU barriers, not a rewritten schedule."""
    features = definition(
        _NATIVE_XC_CONTRACTION_KERNELS,
        "template<bool Cooperative>\n__device__ void density_features_body",
    )
    matrices = _emit_tiled(DEFAULT_XC_MATRIX_SCHEDULE).split(
        "// The compiler owns schedule admission"
    )[0]
    # Count semantic reduction terms in either arithmetic specialization, not
    # individual multiply/add instructions. The independent bilinear below
    # remains the numerical oracle for the actual generated expressions.
    for counter, expressions in (
        (
            "density_terms",
            ("value += d[x][k]*a[y][k];", "value = fma(d[x][k], a[y][k], value);"),
        ),
        (
            "potential_terms",
            (
                "value += am[k][x]*wn[k][y]+wm[k][x]*an[k][y];",
                "value = fma(wm[k][x], an[k][y], fma(am[k][x], wn[k][y], value));",
            ),
        ),
    ):
        for expression in expressions:
            matrices = matrices.replace(
                expression,
                "{"
                + counter
                + ".fetch_add(1,std::memory_order_relaxed);"
                + expression
                + "}",
            )
    batch = emit_native_xc_tile_batches()
    batch = batch[: batch.index("inline void launch_batch_density_typed")].rsplit(
        "template ", 1
    )[0]
    occupied = _emit_occupied_features(DEFAULT_XC_MATRIX_SCHEDULE)
    occupied_bodies = (
        definition(occupied, "__device__ bool occupied_feature_certificate")
        + definition(occupied, "__device__ void tiled_occupied_product_body")
        + definition(
            occupied,
            "template<bool Cooperative = true>\n__device__ void occupied_density_features_body",
        )
    )
    source = tmp_path / "compact-numerics.cpp"
    source.write_text(
        _SIMULATOR
        + DIRECTED_ROUNDING_HOST
        + compact_types()
        + "namespace generativeqc_grid_policy {\n"
        + emit_feature_policy(device=True)
        + "}\n"
        + "namespace generativeqc::dft::cuda_xc_detail { namespace {\n"
        + features
        + _emit_panels()
        + _emit_panels(diagonal_one_sided=True)
        + matrices
        + occupied_bodies
        + "}}\n"
        + batch
        + "}}\n"
        + _NUMERICS
    )
    binary = tmp_path / "compact-numerics"
    native_cxx.build_executable(
        [source],
        binary,
        compile_args=("-std=c++20", "-O2", "-ffp-contract=off", "-pthread"),
        link_args=("-pthread",),
    )
    subprocess.run([str(binary)], check=True, timeout=120)


_PLAN_HEADER = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cassert>
enum class CudaXcAoPrecision { Fp64, Fp32ComputeFp64Storage };
struct CudaXcLayout {
  std::size_t npoint{235}, tile_points{64}, nao{80}, jets{4}, spins{2}, feature_terms{5}, work_jets{4};
  bool local_ao{true}, response{};
  CudaXcAoPrecision ao_precision{CudaXcAoPrecision::Fp64};
};
"""

_PLAN_MAIN = r"""
int main() {
  CudaXcLayout layout;
  const std::vector<std::size_t> offsets{0,0,32,80,120};
  const auto plain=prepare_point_batch_plan(layout,offsets,4,1<<20);
  const auto plan=prepare_point_batch_plan(layout,offsets,4,1<<20,true);
  assert(plan.compact && plan.tiles==4 && plan.ao_elements==4*(64*32+64*48+43*40));
  assert(plan.work_elements==8*(64*32+64*48+43*40));
  assert(plan.potential_elements==2*(32*32+48*48+40*40));
  assert(plan.descriptor_bytes==4*sizeof(CudaXcCompactTile));
  assert(plan.compact_groups==1 && plan.compact_tiles==4 && plan.compact_nonempty_tiles==3);
  assert(plan.device_bytes==(plan.ao_elements+2*plan.feature_elements+plan.total_elements+
      plan.work_elements+plan.potential_elements)*sizeof(double)+plan.descriptor_bytes);
  assert(prepare_point_batch_plan(layout,offsets,4,plan.device_bytes,true).tiles==4);
  assert(prepare_point_batch_plan(layout,offsets,4,plan.device_bytes-1,true).tiles<4);
  const auto fallback=prepare_point_batch_plan(layout,offsets,4,plain.device_bytes,true);
  assert(!fallback.compact && fallback.tiles==plain.tiles && fallback.device_bytes==plain.device_bytes);
  for (auto budget : {std::size_t{0},std::size_t{1},std::size_t{127},plan.device_bytes-1})
    assert(prepare_point_batch_plan(layout,offsets,4,budget,true).device_bytes<=budget);
  layout.npoint=193;
  assert(!prepare_point_batch_plan(layout,offsets,4,1<<20,true).compact);
  layout.npoint=235;
  assert(!prepare_point_batch_plan(layout,{0,0,31,79,119},4,1<<20,true).compact);
  layout.response=true;
  assert(prepare_point_batch_plan(layout,offsets,4,1<<20,true).tiles==1);
  layout.response=false;
  layout.ao_precision=CudaXcAoPrecision::Fp32ComputeFp64Storage;
  assert(prepare_point_batch_plan(layout,offsets,4,1<<20,true).tiles==1);
  layout.ao_precision=CudaXcAoPrecision::Fp64;
  // One unsupported group must not disable independent small groups, nor
  // reserve compact work/matrix storage for its large AO domain.
  layout.npoint=512;
  layout.nao=256;
  const std::vector<std::size_t> mixed{0,0,32,80,120,120,320,360,400};
  const auto partial=prepare_point_batch_plan(layout,mixed,4,2<<20,true);
  assert(partial.compact && partial.tiles==4 && partial.compact_groups==1);
  assert(partial.compact_tiles==4 && partial.compact_nonempty_tiles==3);
  assert(compact_point_batch_admitted(layout,mixed,0,4));
  assert(!compact_point_batch_admitted(layout,mixed,4,8));
  assert(partial.work_elements==8*64*(32+48+40));
  assert(partial.potential_elements==2*(32*32+48*48+40*40));
  const auto ragged=prepare_point_batch_plan(layout,mixed,4,4<<20,true,true);
  assert(ragged.compact && ragged.ragged && ragged.compact_groups==2);
  assert(ragged.compact_nonempty_tiles==6);
  assert(ragged.compact_large_tiles==1 && partial.compact_large_tiles==0);
  assert(ragged.work_elements==8*64*(200+40+40));
  assert(ragged.potential_elements==2*(200*200+40*40+40*40));
  assert(prepare_point_batch_plan(layout,mixed,4,ragged.device_bytes,true,true).tiles==4);
  assert(prepare_point_batch_plan(layout,mixed,4,ragged.device_bytes-1,true,true).tiles<4);
  // Ragged admission charges the actual local matrix beyond 1024 mapped AOs.
  layout.nao=2048;
  const std::vector<std::size_t> wide{0,129,386,899,1924,1924,1924,1924,1924};
  const auto wide_plan=prepare_point_batch_plan(layout,wide,4,64<<20,true,true);
  assert(wide_plan.compact && wide_plan.ragged && wide_plan.compact_nonempty_tiles==4);
  assert(wide_plan.compact_large_tiles==4);
  assert(wide_plan.potential_elements==2*(129*129+257*257+513*513+1025*1025));
  auto oversized=layout;
  oversized.nao=std::numeric_limits<int>::max();
  assert(!compact_point_batch_admitted(oversized,{0,oversized.nao,oversized.nao},0,2,true));
  const auto bounded=prepare_point_batch_plan(layout,wide,4,1<<20,true,true);
  assert(bounded.device_bytes<=std::size_t(1<<20));
  assert(!prepare_point_batch_plan(layout,wide,4,1<<20,false,true).ragged);
  layout.spins=std::numeric_limits<std::size_t>::max();
  try { prepare_point_batch_plan(layout,mixed,4,1<<20,true); assert(false); }
  catch (const std::invalid_argument&) {}
}
"""

_SIMULATOR = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>
using I=std::int64_t;
using std::isfinite;
struct Dim { unsigned x{1},y{1},z{1}; };
thread_local Dim threadIdx,blockIdx;
Dim blockDim,gridDim;
std::barrier<>* block_barrier;
std::array<std::unique_ptr<std::barrier<>>,8> warp_barriers;
std::array<double,256> shuffle_values;
std::atomic<std::size_t> density_terms{},potential_terms{};
#define __global__
#define __device__
#define __shared__ static
void __syncthreads() { block_barrier->arrive_and_wait(); }
std::array<int,256> block_votes;
int __syncthreads_or(int predicate) {
  block_votes[threadIdx.y*blockDim.x+threadIdx.x]=predicate;
  __syncthreads();
  const int result=std::any_of(block_votes.begin(),block_votes.end(),[](int value){return value;});
  __syncthreads();
  return result;
}
double __shfl_down_sync(unsigned,double value,int offset) {
  const unsigned lane=threadIdx.x, warp=lane/32;
  shuffle_values[lane]=value;
  warp_barriers[warp]->arrive_and_wait();
  const double result=lane%32+offset<32 ? shuffle_values[lane+offset] : value;
  warp_barriers[warp]->arrive_and_wait();
  return result;
}
double __shfl_xor_sync(unsigned,double value,int offset,int width=32) {
  // Tiled FP32 AO normalization reduces full-warp participants in width16
  // groups, unlike the one-dimensional point-feature shuffle above.
  const unsigned lane=threadIdx.y*blockDim.x+threadIdx.x,warp=lane/32;
  shuffle_values[lane]=value;
  warp_barriers[warp]->arrive_and_wait();
  const unsigned source=(lane/width)*width+((lane%width)^offset);
  const double result=source/width==lane/width ? shuffle_values[source] : value;
  warp_barriers[warp]->arrive_and_wait();
  return result;
}
bool __any_sync(unsigned, bool value) {
  const unsigned lane=threadIdx.y*blockDim.x+threadIdx.x,warp=lane/32;
  shuffle_values[lane]=value ? 1.0 : 0.0;
  warp_barriers[warp]->arrive_and_wait();
  bool result=false;
  for (unsigned index=warp*32;index<(warp+1)*32;++index)
    result=result || shuffle_values[index]!=0.0;
  warp_barriers[warp]->arrive_and_wait();
  return result;
}
float __double2float_rn(double value) { return float(value); }
float __fadd_rn(float left,float right) { return left+right; }
float __fmul_rn(float left,float right) { return left*right; }
double __dadd_rn(double left,double right) { return left+right; }
double atomicAdd(double* address,double value) {
  std::atomic_ref<double> slot(*address);
  double expected=slot.load(std::memory_order_relaxed);
  while (!slot.compare_exchange_weak(expected,expected+value,std::memory_order_relaxed)) {}
  return expected;
}
double finite(double value,int* error,int node) {
  if (!std::isfinite(value)) std::atomic_ref<int>(*error).store(node+1);
  return value;
}
template<class Body> void launch(Dim grid,Dim block,Body body) {
  gridDim=grid; blockDim=block;
  const unsigned workers=block.x*block.y;
  std::barrier barrier(workers);
  block_barrier=&barrier;
  for (auto& warp : warp_barriers) warp=std::make_unique<std::barrier<>>(32);
  std::vector<std::thread> threads;
  for (unsigned lane=0;lane<workers;++lane)
    threads.emplace_back([&,lane] {
      threadIdx={lane%block.x,lane/block.x,0};
      for (unsigned plane=0;plane<grid.z;++plane)
        for (unsigned row=0;row<grid.y;++row)
          for (unsigned column=0;column<grid.x;++column) {
            blockIdx={column,row,plane};
            barrier.arrive_and_wait();
            body();
            barrier.arrive_and_wait();
          }
    });
  for (auto& thread : threads) thread.join();
}
void close(double value,double expected) {
  assert(std::isfinite(value) && std::abs(value-expected)<=2e-11+2e-12*std::abs(expected));
}
"""

_NUMERICS = r"""
using namespace generativeqc::dft::cuda_xc_detail;
void check_cross_fma_range_fallback() {
  constexpr I active=16,count=49,panel=active*count;
  // Exercise both sides of a shared-panel boundary and the partial last
  // panel. Cancellation must recover the finite ordered sum even when an
  // earlier panel supplied the accumulator that triggers the overflow.
  for (I point : {0,14,15,16,30,31})
    for (I distance : {I{1}, I{33}}) {
    if (point + distance >= count) continue;
  for (int sign : {-1,1}) for (bool swapped : {false,true}) {
    const double large=sign*0x1.8p1023,leg=sign*0x1p1022;
    std::vector<double> ao(4*panel),coefficients(4*count),weights(count,1.0),
        work(panel),potential(active*active);
    const I first=point*active,second=first+distance*active;
    ao[first]=1.0;
    ao[panel+first+1]=1.0;
    coefficients[count+point]=large;
    ao[second]=ao[second+1]=1.0;
    ao[panel+second]=swapped ? 1.0 : -1.0;
    ao[panel+second+1]=swapped ? -1.0 : 1.0;
    coefficients[count+point+distance]=leg;
    int error=0;
    launch({7,1,1},{128,1,1},[&] {
      compact_potential_panels_body(ao.data(),coefficients.data(),weights.data(),
          active,count,1,4,1,work.data(),&error);
    });
    assert(error==0);
    assert(work[first]==0.0 && work[first+1]==large);
    assert(work[second]==(swapped ? leg : -leg));
    assert(work[second+1]==(swapped ? -leg : leg));
    launch({1,1,1},{16,16,1},[&] {
      tiled_potential_body<true,double>(ao.data(),work.data(),active,count,1,nullptr,
          potential.data(),nullptr,false,&error,nullptr,active,0);
    });
    assert(error==0);
    // Independent A W^T + W A^T: the second point's off-diagonal
    // legs cancel exactly, preserving the first point's large contribution.
    assert(potential[1]==large && potential[active]==large);
    assert(potential[0]==(swapped ? 2*leg : -2*leg));
    assert(potential[active+1]==(swapped ? -2*leg : 2*leg));
    for (double value : potential) assert(std::isfinite(value));
  }
  }
}

void check_diagonal_ranges() {
  constexpr I active=16,count=16,panel=active*count;
  for (int trial=0;trial<3;++trial) {
    std::vector<double> ao(4*panel),coefficients(5*count),weights(count),work(4*panel),
        diagonal_work(4*panel),baseline(active*active),candidate(active*active);
    if (trial==0) {
      std::fill_n(ao.begin()+panel,active,1e-100);
      coefficients[4*count]=5e307;
      weights[0]=4e100;
    } else if (trial==1) {
      ao[panel]=ao[panel+active+1]=0x1p300;
      ao[panel+1]=ao[panel+active]=0x1p-600;
      coefficients[4*count]=0x1p-475;
      coefficients[4*count+1]=-0x1p-475;
      weights[0]=weights[1]=0x1p800;
    } else {
      ao[panel]=0x1p-60;
      ao[panel+1]=0x1p100;
      coefficients[4*count]=0x1p-1020;
      weights[0]=0x1p1000;
    }
    int error=0;
    launch({2,1,1},{128,1,1},[&] {
      compact_potential_panels_body(ao.data(),coefficients.data(),weights.data(),
          active,count,1,5,4,work.data(),&error);
      compact_diagonal_potential_panels_body(ao.data(),coefficients.data(),weights.data(),
          active,count,1,5,4,diagonal_work.data(),&error);
    });
    assert(error==0 && work==diagonal_work);
    launch({1,1,1},{16,16,1},[&] {
      tiled_potential_body<true,double>(ao.data(),work.data(),active,count,4,nullptr,
          baseline.data(),nullptr,false,&error,nullptr,active,0);
      tiled_potential_body<true,double,true>(ao.data(),diagonal_work.data(),active,count,4,nullptr,
          candidate.data(),nullptr,false,&error,nullptr,active,0,weights.data());
    });
    assert(error==0 && candidate==baseline);
    for (double value : candidate) assert(std::isfinite(value));
    if (trial==0) close(candidate[1],2e208);
    else if (trial==1) assert(candidate[1]==0.0);
    else assert(candidate[1]==0x1p19);
  }
}
int main() {
  constexpr I full_n=64,spins=2,jets=4,terms=5,work_jets=4;
  std::vector<std::size_t> ids;
  for (std::size_t ao=0;ao<32;++ao) ids.push_back(2*ao);
  for (std::size_t ao=16;ao<63;++ao) ids.push_back(ao);
  for (std::size_t ao=16;ao<63;++ao) ids.push_back(ao);
  std::vector<CudaXcCompactTile> tiles{{0,64,0,0,0,0,0},{64,64,32,0,0,0,0},
      {128,64,47,32,4*64*32,8*64*32,2*32*32},
      {192,33,47,79,4*64*(32+47),8*64*(32+47),2*(32*32+47*47)}};
  const I ao_size=4*(64*32+97*47),work_size=8*(64*32+97*47);
  std::vector<double> ao(ao_size),work(work_size),features(spins*terms*225),coefficients(features.size()),
      weights(225),point_totals(3*225),local(2*(32*32+2*47*47)),potential(spins*full_n*full_n),
      expected(potential.size()),density(potential.size());
  for (std::size_t index=0;index<ao.size();++index) ao[index]=0.03*std::sin(double(index+1));
  for (I spin=0;spin<spins;++spin)
    for (I row=0;row<full_n;++row)
      for (I col=0;col<full_n;++col)
        density[(spin*full_n+row)*full_n+col]=(row==col ? 0.8 : 0.0)+0.0009765625*(row+1)*(col+1)/(spin+1);
  for (std::size_t index=0;index<coefficients.size();++index)
    coefficients[index]=0.07*std::cos(double(index+1));
  for (I point=0;point<225;++point) weights[point]=0.1+0.001*point;
  for (std::size_t index=0;index<point_totals.size();++index) point_totals[index]=0.01*index;
  int error=0;
  launch({3,4,32},{16,16,1},[&] {
    batch_density_products(tiles.data(),density.data(),ao.data(),work.data(),full_n,spins,
                            work_jets,ids.data(),&error,{});
  });
  // Dense scalar D*AO is an independent reference for every selected row/jet.
  for (const auto& tile : tiles)
    for (I spin=0;spin<spins;++spin)
      for (I jet=0;jet<jets;++jet)
        for (I point=0;point<I(tile.count);++point)
          for (I mu=0;mu<I(tile.active);++mu) {
            double value=0.0;
            for (I nu=0;nu<I(tile.active);++nu)
              value+=density[(spin*full_n+ids[tile.map_offset+mu])*full_n+ids[tile.map_offset+nu]]*
                  ao[tile.ao_offset+(jet*tile.count+point)*tile.active+nu];
            close(work[tile.work_offset+((spin*jets+jet)*tile.count+point)*tile.active+mu],value);
          }
  launch({32,4,1},{128,1,1},[&] {
    batch_density_features(tiles.data(),ao.data(),work.data(),features.data(),0,spins,jets,
                            work_jets,terms,2,ids.data(),&error,{});
  });
  for (const auto& tile : tiles)
    for (I spin=0;spin<spins;++spin)
      for (I point=0;point<I(tile.count);++point) {
        double reference[5]{};
        for (I mu=0;mu<I(tile.active);++mu) {
          const auto source=tile.ao_offset+point*tile.active+mu;
          const auto product=tile.work_offset+(spin*jets*tile.count+point)*tile.active+mu;
          reference[0]+=ao[source]*work[product];
          for (I jet=1;jet<4;++jet) {
            reference[jet]+=2*ao[source+jet*tile.count*tile.active]*work[product];
            reference[4]+=0.5*ao[source+jet*tile.count*tile.active]*work[product+jet*tile.count*tile.active];
          }
        }
        for (I term=0;term<terms;++term)
          close(features[tile.begin*spins*terms+(spin*terms+term)*tile.count+point],reference[term]);
      }
  launch({64,4,1},{128,1,1},[&] {
    batch_potential_panels(tiles.data(),ao.data(),coefficients.data(),weights.data(),work.data(),
                            0,spins,terms,work_jets,&error);
  });
  launch({6,1,8},{16,16,1},[&] {
    batch_local_potentials(tiles.data(),ao.data(),work.data(),local.data(),spins,work_jets,&error);
  });
  std::size_t selected_density=0,incumbent_density=0,selected_potential=0,incumbent_potential=0;
  for (const auto& tile : tiles) {
    const auto columns=(tile.active+15)/16,padded_columns=16*columns,padded_points=16*((tile.count+15)/16);
    selected_density+=spins*work_jets*tile.active*tile.count*padded_columns;
    incumbent_density+=spins*work_jets*padded_columns*padded_points*padded_columns;
    selected_potential+=spins*work_jets*tile.active*(tile.active+1)/2*padded_points;
    incumbent_potential+=spins*work_jets*columns*(columns+1)/2*16*16*padded_points;
  }
  assert(density_terms.load()==selected_density && selected_density<incumbent_density);
  assert(potential_terms.load()==selected_potential && selected_potential<incumbent_potential);
  double totals[3]{},reference_totals[3]{};
  launch({2,1,1},{128,1,1},[&] {
    batch_ordered_scatter(tiles.data(),4,local.data(),point_totals.data(),0,ids.data(),full_n,
                          potential.data(),totals,&error);
  });
  // Explicit unfactored AO bilinears do not use packed work or local matrices.
  for (const auto& tile : tiles) {
    for (I spin=0;spin<spins;++spin)
      for (I mu=0;mu<I(tile.active);++mu)
        for (I nu=mu;nu<I(tile.active);++nu) {
          double value=0.0;
          for (I point=0;point<I(tile.count);++point) {
            const auto left=tile.ao_offset+point*tile.active+mu;
            const auto right=tile.ao_offset+point*tile.active+nu;
            const auto coefficient=tile.begin*spins*terms+spin*terms*tile.count+point;
            double integrand=coefficients[coefficient]*ao[left]*ao[right];
            for (I jet=1;jet<4;++jet) {
              const auto offset=jet*tile.count*tile.active;
              integrand+=coefficients[coefficient+jet*tile.count]*
                  (ao[left+offset]*ao[right]+ao[left]*ao[right+offset]);
              integrand+=coefficients[coefficient+4*tile.count]*ao[left+offset]*ao[right+offset];
            }
            value+=weights[tile.begin+point]*integrand;
          }
          const auto row=ids[tile.map_offset+mu],col=ids[tile.map_offset+nu];
          expected[(spin*full_n+row)*full_n+col]+=value;
          expected[(spin*full_n+col)*full_n+row]=expected[(spin*full_n+row)*full_n+col];
        }
    for (I channel=0;channel<3;++channel) {
      double value=0.0;
      for (I point=0;point<I(tile.count);++point)
        value+=point_totals[3*tile.begin+channel*tile.count+point];
      reference_totals[channel]+=value;
    }
  }
  for (std::size_t index=0;index<potential.size();++index) close(potential[index],expected[index]);
  for (I channel=0;channel<3;++channel) assert(totals[channel]==reference_totals[channel]);
  const auto serial_potential=potential;
  const std::array<double,3> serial_totals{totals[0],totals[1],totals[2]};
  std::fill(potential.begin(),potential.end(),0.0);
  std::fill(std::begin(totals),std::end(totals),0.0);
  launch({2,4,1},{128,1,1},[&] {
    batch_ordered_scatter<true>(tiles.data(),4,local.data(),point_totals.data(),0,ids.data(),full_n,
                                potential.data(),totals,&error);
  });
  assert(potential==serial_potential);
  for (I channel=0;channel<3;++channel) assert(totals[channel]==serial_totals[channel]);
  assert(error==0);
  std::fill(potential.begin(),potential.end(),0.0);
  std::fill(std::begin(totals),std::end(totals),0.0);
  launch({64,4,1},{128,1,1},[&] {
    batch_diagonal_potential_panels(tiles.data(),ao.data(),coefficients.data(),weights.data(),work.data(),
                                     0,spins,terms,work_jets,&error);
  });
  launch({6,1,8},{16,16,1},[&] {
    batch_local_diagonal_potentials<float>(tiles.data(),ao.data(),work.data(),local.data(),spins,
                                           work_jets,&error,weights.data());
  });
  for (double value : local) assert(value==double(float(value)));
  launch({2,1,1},{128,1,1},[&] {
    batch_ordered_scatter(tiles.data(),4,local.data(),point_totals.data(),0,ids.data(),full_n,
                           potential.data(),totals,&error);
  });
  for (std::size_t index=0;index<potential.size();++index)
    assert(std::abs(potential[index]-expected[index])<=1e-8);
  for (I channel=0;channel<3;++channel) assert(totals[channel]==reference_totals[channel]);
  assert(error==0);
  // Exercise the actual occupied batch specialization with a nonzero map and
  // scratch offset. A representable control remains eligible; underflow must
  // recompute from stored D without overwriting neighboring scratch owners.
  for (bool underflow : {false,true}) {
    const I compact_active=17,compact_points=3,compact_nao=24,compact_spins=2;
    const size_t ao_offset=5,work_offset=7,map_offset=4;
    const size_t work_capacity=compact_spins*4*compact_points*compact_active;
    std::vector<size_t> compact_ids(map_offset+compact_active);
    for (I row=0;row<compact_active;++row) compact_ids[map_offset+row]=row+2;
    std::vector<double> frame(compact_spins*compact_nao*compact_nao),
        stored(frame.size()),compact_ao(ao_offset+4*compact_points*compact_active),
        compact_work(work_offset+work_capacity+5,-123.0),
        compact_features(compact_spins*5*compact_points,-456.0);
    frame[2]=underflow ? 1e-200 : 1.0;
    frame[3]=underflow ? 1.0 : 0.0;
    for (I row=0;row<compact_nao;++row)
      for (I column=0;column<compact_nao;++column)
        stored[row*compact_nao+column]=std::fma(frame[row],frame[column],0.0);
    for (I jet=0;jet<4;++jet)
      for (I point=0;point<compact_points;++point)
        compact_ao[ao_offset+(jet*compact_points+point)*compact_active]=
            (jet+1)*(underflow ? 1e200 : 0.25);
    CudaXcCompactTile compact_tile{11,size_t(compact_points),size_t(compact_active),
        map_offset,ao_offset,work_offset,0};
    CudaXcOccupiedDensity witness{stored.data(),frame.data(),size_t(compact_nao),
        size_t(compact_spins),{1,0},1};
    launch({2,1,8},{16,16,1},[&] {
      batch_density_products<double,true>(&compact_tile,stored.data(),compact_ao.data(),
          compact_work.data(),compact_nao,compact_spins,4,compact_ids.data(),&error,witness);
    });
    launch({2,1,1},{128,1,1},[&] {
      batch_density_features<true>(&compact_tile,compact_ao.data(),compact_work.data(),
          compact_features.data(),11,compact_spins,4,4,5,2,compact_ids.data(),&error,witness);
    });
    const double ordinary[5]{0.0625,0.25,0.375,0.5,0.90625};
    for (I spin=0;spin<compact_spins;++spin)
      for (I term=0;term<5;++term)
        for (I point=0;point<compact_points;++point)
          close(compact_features[(spin*5+term)*compact_points+point],
              underflow || spin ? 0.0 : ordinary[term]);
    for (size_t offset=0;offset<work_offset;++offset) assert(compact_work[offset]==-123.0);
    for (size_t offset=work_offset+work_capacity;offset<compact_work.size();++offset)
      assert(compact_work[offset]==-123.0);
    assert(error==0);
  }
  // Exercise 2x2 register-blocked compact kernels (32x32 tile per 16x16 CTA):
  // FP64 dense, FP32 exponent-scaled dense, FP64 provisional occupied, and
  // FP64/FP32 diagonal local potentials against the same independent oracles.
  {
    std::vector<double> work2(work_size, -77.0);
    launch({2,2,32},{16,16,1},[&] {
      batch_density_products_2x2<double,false>(tiles.data(),density.data(),ao.data(),work2.data(),
          full_n,spins,work_jets,ids.data(),&error,{});
    });
    for (const auto& tile : tiles)
      for (I spin=0;spin<spins;++spin)
        for (I jet=0;jet<jets;++jet)
          for (I point=0;point<I(tile.count);++point)
            for (I mu=0;mu<I(tile.active);++mu) {
              double value=0.0;
              for (I nu=0;nu<I(tile.active);++nu)
                value+=density[(spin*full_n+ids[tile.map_offset+mu])*full_n+ids[tile.map_offset+nu]]*
                    ao[tile.ao_offset+(jet*tile.count+point)*tile.active+nu];
              close(work2[tile.work_offset+((spin*jets+jet)*tile.count+point)*tile.active+mu],value);
            }
    assert(error==0);

    std::fill(work2.begin(),work2.end(),-77.0);
    launch({2,2,32},{16,16,1},[&] {
      batch_density_products_2x2<float,false>(tiles.data(),density.data(),ao.data(),work2.data(),
          full_n,spins,work_jets,ids.data(),&error,{});
    });
    for (const auto& tile : tiles)
      for (I spin=0;spin<spins;++spin)
        for (I jet=0;jet<jets;++jet)
          for (I point=0;point<I(tile.count);++point)
            for (I mu=0;mu<I(tile.active);++mu) {
              double value=0.0;
              for (I nu=0;nu<I(tile.active);++nu)
                value+=density[(spin*full_n+ids[tile.map_offset+mu])*full_n+ids[tile.map_offset+nu]]*
                    ao[tile.ao_offset+(jet*tile.count+point)*tile.active+nu];
              assert(std::abs(work2[tile.work_offset+((spin*jets+jet)*tile.count+point)*tile.active+mu]-value)<=1e-6);
            }
    assert(error==0);

    // Provisional occupied 2x2 projection (active=35 > 32 tests both 16-wide sub-tiles).
    const I occ_active=35,occ_points=37,occ_nao=40,occ_spins=2;
    std::vector<size_t> occ_ids(occ_active);
    for (I row=0;row<occ_active;++row) occ_ids[row]=row+2;
    std::vector<double> occ_frame(occ_spins*occ_nao*occ_nao,0.0),occ_stored(occ_frame.size(),0.0),
        occ_ao(4*occ_points*occ_active),occ_work(occ_spins*4*occ_points*occ_active,-99.0),
        occ_feat(occ_spins*5*occ_points,0.0);
    for (I row=0;row<occ_nao;++row) {
      occ_frame[row]=0.1*std::sin(double(row+1));
      occ_frame[occ_nao+row]=0.1*std::cos(double(row+2));
      occ_frame[occ_nao*occ_nao+row]=0.07*std::sin(double(2*row+3));
    }
    for (I spin=0;spin<occ_spins;++spin) {
      const I nocc=spin==0 ? 2 : 1;
      for (I r=0;r<occ_nao;++r)
        for (I c=0;c<occ_nao;++c) {
          double s=0.0;
          for (I o=0;o<nocc;++o) s+=occ_frame[(spin*occ_nao+o)*occ_nao+r]*occ_frame[(spin*occ_nao+o)*occ_nao+c];
          occ_stored[(spin*occ_nao+r)*occ_nao+c]=s;
        }
    }
    for (std::size_t idx=0;idx<occ_ao.size();++idx) occ_ao[idx]=0.05*std::cos(double(idx+3));
    CudaXcCompactTile occ_tile{0,size_t(occ_points),size_t(occ_active),0,0,0,0};
    CudaXcOccupiedDensity occ_witness{occ_stored.data(),occ_frame.data(),size_t(occ_nao),
        size_t(occ_spins),{2,1},1,true};
    launch({2,2,8},{16,16,1},[&] {
      batch_density_products_2x2<double,true>(&occ_tile,occ_stored.data(),occ_ao.data(),
          occ_work.data(),occ_nao,occ_spins,4,occ_ids.data(),&error,occ_witness);
    });
    launch({32,1,1},{128,1,1},[&] {
      batch_density_features<true>(&occ_tile,occ_ao.data(),occ_work.data(),occ_feat.data(),
          0,occ_spins,4,4,5,2,occ_ids.data(),&error,occ_witness);
    });
    for (I spin=0;spin<occ_spins;++spin)
      for (I point=0;point<occ_points;++point) {
        double ref[5]{};
        for (I mu=0;mu<occ_active;++mu)
          for (I nu=0;nu<occ_active;++nu) {
            const double d_mn=occ_stored[(spin*occ_nao+occ_ids[mu])*occ_nao+occ_ids[nu]];
            const double a_m0=occ_ao[point*occ_active+mu],a_n0=occ_ao[point*occ_active+nu];
            ref[0]+=d_mn*a_m0*a_n0;
            for (I j=1;j<4;++j) {
              const double a_mj=occ_ao[(j*occ_points+point)*occ_active+mu];
              const double a_nj=occ_ao[(j*occ_points+point)*occ_active+nu];
              ref[j]+=2.0*d_mn*a_mj*a_n0;
              ref[4]+=0.5*d_mn*a_mj*a_nj;
            }
          }
        for (I t=0;t<5;++t) close(occ_feat[(spin*5+t)*occ_points+point],ref[t]);
      }
    assert(error==0);

    // 2x2 diagonal local potentials (FP64 and FP32) vs independent bilinear oracle.
    launch({64,4,1},{128,1,1},[&] {
      batch_diagonal_potential_panels(tiles.data(),ao.data(),coefficients.data(),weights.data(),
          work.data(),0,spins,terms,work_jets,&error);
    });
    std::fill(local.begin(),local.end(),0.0);
    std::fill(potential.begin(),potential.end(),0.0);
    std::fill(std::begin(totals),std::end(totals),0.0);
    launch({3,1,8},{16,16,1},[&] {
      batch_local_diagonal_potentials_2x2<double>(tiles.data(),ao.data(),work.data(),local.data(),
          spins,work_jets,&error,weights.data());
    });
    launch({2,1,1},{128,1,1},[&] {
      batch_ordered_scatter(tiles.data(),4,local.data(),point_totals.data(),0,ids.data(),full_n,
          potential.data(),totals,&error);
    });
    for (std::size_t index=0;index<potential.size();++index) close(potential[index],expected[index]);
    assert(error==0);

    std::fill(local.begin(),local.end(),0.0);
    std::fill(potential.begin(),potential.end(),0.0);
    std::fill(std::begin(totals),std::end(totals),0.0);
    launch({3,1,8},{16,16,1},[&] {
      batch_local_diagonal_potentials_2x2<float>(tiles.data(),ao.data(),work.data(),local.data(),
          spins,work_jets,&error,weights.data());
    });
    for (double value : local) assert(value==double(float(value)));
    launch({2,1,1},{128,1,1},[&] {
      batch_ordered_scatter(tiles.data(),4,local.data(),point_totals.data(),0,ids.data(),full_n,
          potential.data(),totals,&error);
    });
    for (std::size_t index=0;index<potential.size();++index)
      assert(std::abs(potential[index]-expected[index])<=1e-8);
    assert(error==0);
  }
  check_diagonal_ranges();
  check_cross_fma_range_fallback();
}
"""
