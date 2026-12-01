"""Execute the production AO evaluator against an independent Leibniz oracle.

The harness supplies packed fixtures directly: it tests evaluation, not basis
construction, the native library ABI, or a complete DFT endpoint.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.dft.ao_axis import spatial_jet_products
from generativeqc_compiler.integral.expr import RematerializationPolicy

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def ao_probe(tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx) -> Path:
    """Compile the actual evaluator and its generated axis-AD dependency."""
    source = (ROOT / "src/dft/ao_grid.cpp").read_text(encoding="utf-8")
    helpers = source[source.index("namespace {") : source.index("AoBasis::AoBasis")]
    evaluate = source[source.index("void AoBasis::evaluate(") :]
    # Isolate the exact evaluator and its polynomial helper. The class fields
    # match AoBasis; the packed constructor deliberately is not under test.
    harness = (
        r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>
#include "dft/generated_ao_axis.hpp"
namespace molecule {
using Component = std::array<unsigned,3>;
std::vector<Component> cartesian_components(unsigned degree) {
  std::vector<Component> out;
  for (int x=degree; x>=0; --x)
    for (int y=degree-x; y>=0; --y)
      out.push_back({unsigned(x),unsigned(y),degree-unsigned(x+y)});
  return out;
}
}
namespace generativeqc::dft {
struct AoBasis {
  std::size_t natom{}, nprimitive{}, nao{};
  std::vector<double> packed;
  void evaluate(const double*,std::size_t,unsigned,std::size_t,std::size_t,
                double*,std::size_t,const std::size_t*) const;
};
"""
        + helpers
        + evaluate
        + r"""
using Component = molecule::Component;
template<unsigned Order>
void check_ordered_products() {
  using Axis = std::array<double, Order+1>;
  constexpr unsigned slots = (Order+1)*(Order+2)*(Order+3)/6;
  const auto check = [](double radial, const Axis& xs, const Axis& ys, const Axis& zs) {
    std::array<double, slots> expected, actual;
    for(unsigned slot=0;slot<slots;++slot) expected[slot] = slot%2 ? -0.0 : 0.125;
    actual = expected;
    unsigned slot = 0;
    for(unsigned degree=0;degree<=Order;++degree)
      for(const auto& powers:molecule::cartesian_components(degree))
        expected[slot++] += ((radial*xs[powers[0]])*ys[powers[1]])*zs[powers[2]];
    generativeqc::dft::generated_ao::accumulate_spatial_jets(radial,xs,ys,zs,actual);
    for(unsigned index=0;index<slots;++index)
      assert(std::bit_cast<std::uint64_t>(actual[index]) ==
             std::bit_cast<std::uint64_t>(expected[index]));
  };
  const auto axis_values = [](double value) {
    Axis values;
    for(unsigned index=0;index<=Order;++index) values[index] = value*(index+1);
    return values;
  };
  // Reassociation of these products can overflow, resurrect an underflowed
  // prefix, or lose a negative zero even though every input is finite.
  check(1e-230,axis_values(1e230),axis_values(1e230),axis_values(1.0));
  check(1e-250,axis_values(1e-100),axis_values(1e200),axis_values(1e100));
  check(-0.0,axis_values(0.3),axis_values(0.7),axis_values(1.1));
  check(-1.3,axis_values(0.3),axis_values(-0.7),axis_values(1.1));
}
long double axis(unsigned l,unsigned d,long double alpha,long double x) {
  // Direct Leibniz rule with explicit Gaussian derivatives through order 3;
  // independent of the production repeated polynomial differentiation.
  const long double h[] = {1, -2*alpha*x, 4*alpha*alpha*x*x-2*alpha,
                          -8*alpha*alpha*alpha*x*x*x+12*alpha*alpha*x};
  const unsigned choose[4][4]={{1,0,0,0},{1,1,0,0},{1,2,1,0},{1,3,3,1}};
  long double total=0;
  for(unsigned k=0;k<=std::min(l,d);++k) {
    long double falling=1;
    for(unsigned i=0;i<k;++i) falling*=l-i;
    total+=choose[d][k]*falling*std::pow(x,l-k)*h[d-k];
  }
  return total;
}
generativeqc::dft::AoBasis fixture(bool expanded) {
  generativeqc::dft::AoBasis b;
  b.natom=2; b.nprimitive=6;
  b.packed={0,0,0, 0.3,-0.2,0.1, 1.7,0.4, 0.51,-0.17, 0.13,0.8,
                                      1.7,0.4, 0.51,-0.17, 0.13,0.8};
  for(unsigned atom=0;atom<2;++atom) {
    for(unsigned l=0;l<=3;++l) {
      for(auto powers:molecule::cartesian_components(l)) {
        std::array<double,16> r{};
        r[0]=atom;r[1]=3*atom;r[2]=3;r[3]=1;
        for(unsigned k=0;k<3;++k) r[4+k]=powers[k];
        r[7]=1;
        b.packed.insert(b.packed.end(),r.begin(),r.end());++b.nao;
      }
    }
    if(expanded) {
      // Real d_z2 and f_z3 combinations with signed component weights.
      for(unsigned z=0;z<=1;++z) {
        std::array<double,16> r{};
        r[0]=atom;r[1]=3*atom;r[2]=3;r[3]=3;
        r[4]=2;r[6]=z;r[7]=-0.5;
        r[9]=2;r[10]=z;r[11]=-0.5;
        r[14]=2+z;r[15]=1;
        b.packed.insert(b.packed.end(),r.begin(),r.end());++b.nao;
      }
    }
  }
  return b;
}
int main(int argc,char** argv) {
  assert(argc==4);
  const unsigned order=std::atoi(argv[1]);
  const bool expanded=std::atoi(argv[2]);
  const unsigned mode=std::atoi(argv[3]);
  if(mode==18) {
    check_ordered_products<0>();
    check_ordered_products<1>();
    check_ordered_products<2>();
    check_ordered_products<3>();
    return 0;
  }
  auto b=fixture(expanded);
  std::vector<double> points={0,0,0, .1,-.2,.3, 1.1,.7,-.9, -2.1,.5,1.7};
  std::vector<std::size_t> ids;
  const std::size_t begin=mode==6 ? 2 : 0;
  const std::size_t end=mode==6 ? b.nao-2 : b.nao;
  if(mode==1) ids={0,3,8,b.nao-1};
  else if(mode==7) ids={2,3,4,6,7,9,10,11,13,14,15,16,18,19,b.nao-3,b.nao-1};
  else if(mode==8) ids={4,5,6,9,12,19,b.nao-1};
  else for(std::size_t index=begin;index<end;++index) ids.push_back(index);
  const auto* selected=(mode==1 || mode==7 || mode==8) ? ids.data() : nullptr;
  if(mode==2) points.assign(3,1e150);
  if(mode==3) points.clear();
  if(mode==4) points[0]=std::numeric_limits<double>::quiet_NaN();
  if(mode==5) { ids={1,1}; selected=ids.data(); }
  if(mode==8) {
    // A selected span must not evaluate a poisoned, omitted shell component.
    b.packed[3*b.natom+2*b.nprimitive+16*3+7]=std::numeric_limits<double>::quiet_NaN();
  }
  if(mode==9) {
    // Adjacent records need not have identical primitive ranges even at one center.
    for(std::size_t index=0;index<b.nao;++index) {
      auto* record=b.packed.data()+3*b.natom+2*b.nprimitive+16*index;
      record[1]+=index%2;
      record[2]-=std::max(index%2,index%3);
    }
  }
  if(mode==12) {
    b.packed[3*b.natom+1]=std::numeric_limits<double>::max();
    b.packed[3*b.natom+2*b.nprimitive+7]=std::numeric_limits<double>::max();
  }
  if(mode==13) ids.clear();
  if(mode==14) { ids={3,1}; selected=ids.data(); }
  if(mode==15) { ids={b.nao}; selected=ids.data(); }
  const std::size_t npoint=points.size()/3, jets=(order+1)*(order+2)*(order+3)/6;
  std::vector<double> guarded(jets*npoint*ids.size()+2,12345.0);
  bool rejected=false;
  bool nonfinite=false;
  try {
    b.evaluate(points.data(),npoint,mode==17 ? 4 : order,mode==11 ? b.nao : begin,
               ids.size(),mode==16 ? nullptr : guarded.data()+1,
               guarded.size()-(mode==10 ? 3 : 2),selected);
  } catch(const std::invalid_argument&) {rejected=true;}
    catch(const std::runtime_error&) {nonfinite=true;}
  assert(rejected==(mode==4 || mode==5 || mode==10 || mode==11 || mode>=14));
  assert(nonfinite==(mode==12));
  assert(guarded.front()==12345.0 && guarded.back()==12345.0);
  if(rejected || nonfinite || mode==3) return 0;
  if(mode==2) {
    assert(std::all_of(guarded.begin()+1,guarded.end()-1,[](double x){return x==0;}));
    return 0;
  }
  std::size_t jet=0;
  for(unsigned degree=0;degree<=order;++degree)
    for(Component d:molecule::cartesian_components(degree)) {
      for(std::size_t point=0;point<npoint;++point)
        for(std::size_t ao=0;ao<ids.size();++ao) {
          const auto* r=b.packed.data()+3*b.natom+2*b.nprimitive+16*ids[ao];
          long double xyz[3],r2=0;
          for(unsigned k=0;k<3;++k) {
            xyz[k]=static_cast<long double>(points[3*point+k])-b.packed[3*std::size_t(r[0])+k];
            r2+=xyz[k]*xyz[k];
          }
          long double expected=0;
          for(std::size_t p=r[1];p<r[1]+r[2];++p) {
            const auto* primitive=b.packed.data()+3*b.natom+2*p;
            const long double alpha=primitive[0];
            for(unsigned t=0;t<unsigned(r[3]);++t) {
              long double value=primitive[1]*std::exp(-alpha*r2)*r[7+4*t];
              for(unsigned k=0;k<3;++k) value*=axis(unsigned(r[4+4*t+k]),d[k],alpha,xyz[k]);
              expected+=value;
            }
          }
          const auto actual=guarded[1+(jet*npoint+point)*ids.size()+ao];
          assert(std::isfinite(actual));
          assert(std::abs(actual-expected)<=1e-12L+5e-13L*std::abs(expected));
        }
      ++jet;
    }
  return 0;
}
"""
    )
    directory = tmp_path_factory.mktemp("ao-jets")
    cpp, executable = directory / "probe.cpp", directory / "probe"
    cpp.write_text(harness, encoding="utf-8")
    native_cxx.build_executable(
        [cpp],
        executable,
        compile_args=(
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            f"-I{ROOT / 'src'}",
        ),
        compile_timeout=30,
    )
    return executable


@pytest.mark.parametrize("order", range(4))
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("mode", [0, 1, 6, 7, 8, 9])
def test_ao_jets_match_independent_leibniz(
    ao_probe: Path, order: int, expanded: bool, mode: int
) -> None:
    subprocess.run(
        [str(ao_probe), str(order), str(int(expanded)), str(mode)],
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize("mode", [2, 3, 4, 5, 12])
def test_underflow_empty_and_invalid_inputs(ao_probe: Path, mode: int) -> None:
    subprocess.run([str(ao_probe), "3", "1", str(mode)], check=True, timeout=10)


def test_generated_products_preserve_binary64_order(ao_probe: Path) -> None:
    """Compare every generated slot against independent serial FP64 products."""
    subprocess.run([str(ao_probe), "3", "1", "18"], check=True, timeout=10)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_spatial_jet_lowering_shares_multiply_work(order: int) -> None:
    """Require reduced scalar work, independent of source spelling or names."""
    graph, roots = spatial_jet_products(order)
    plan = graph.materialization_plan(
        roots, RematerializationPolicy.inline_single_use_values()
    )
    assert plan.arithmetic_operation_count < 3 * len(roots)
