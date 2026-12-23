"""Deferred H2D copies must borrow owner storage, not a returned stack frame."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _definition(source: str, signature: str) -> str:
    start = source.index(signature)
    brace = source.index("{", start)
    depth, end = 1, brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def test_host_xc_staging_keeps_copy_sources_alive(
    tmp_path: Path, native_cxx: object
) -> None:
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    # Use the method's own closing brace so adjacent controller helpers cannot
    # become part of this host-XC lifetime probe.
    body = _definition(source, "  CudaXcView stage_xc(")
    # This probe executes the host route. Keep the extracted host body tied to
    # production while excluding the independent resident VV10 enqueue path.
    body = (
        "std::uint64_t next_generation) {\n"
        + body[body.index("    const auto bytes = elements * sizeof(double);") :]
    )
    # Compile the production dispatch inventory too, so this lifetime probe
    # exercises the registered route rather than reconstructing its selection.
    registry_start = source.index("using HostRksXc =")
    registry_end = source.index("}();", registry_start) + len("}();")
    registry = source[registry_start:registry_end]
    harness = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#include <iostream>
#include "dft/semilocal_family.hpp"
using generativeqc::dft::SemilocalFamily;
using generativeqc::dft::kSemilocalFamilyMetadata;
using generativeqc::dft::semilocal_family_code;
using generativeqc::dft::semilocal_family_from_code;
using AoBasis = int;
using MolecularGrid = int;
using XcDensitySource = int;
int selected_route = -1;
namespace scf { struct ScfOptions {
 enum class XcExecutionSchedule { DeviceFused, HostUnfused };
 XcExecutionSchedule xc_execution_schedule=XcExecutionSchedule::HostUnfused;
}; }
struct CudaXcView { std::uint64_t generation; std::size_t n; unsigned spins;
 double* potential; double* totals; int* error; int stream; };
struct DeviceXC { void enqueue(double*,std::size_t,std::uint64_t) {}
 CudaXcView view(std::uint64_t) { return {}; } };
struct XcIntegral { std::vector<double> potential=std::vector<double>(4,3);
 double energy=2.5, electrons=2; };
struct SpinXcIntegral { std::array<std::vector<double>,2> potential{
 std::vector<double>(4,3),std::vector<double>(4,4)};
 double energy=2.5; std::array<double,2> electrons{1,1}; };
#define RKS_STUB(name, route) \
XcIntegral name(const AoBasis&, const MolecularGrid&, const std::vector<double>&, \
                std::size_t, XcDensitySource) { selected_route=route; return {}; }
#define UKS_STUB(name, route) \
SpinXcIntegral name(const AoBasis&, const MolecularGrid&, const std::vector<double>&, \
                    const std::vector<double>&, std::size_t) { selected_route=route; return {}; }
RKS_STUB(integrate_lda_xc_pw_rks, 0)
RKS_STUB(integrate_pbe_rks_with_tail, 1)
RKS_STUB(integrate_r2scan_rks, 2)
RKS_STUB(integrate_b3lyp_rks, 3)
RKS_STUB(integrate_wb97mv_rks, 4)
RKS_STUB(integrate_gqc_rxn3c_rks, 5)
UKS_STUB(integrate_lda_xc_pw_uks, 6)
UKS_STUB(integrate_pbe_uks, 7)
UKS_STUB(integrate_r2scan_uks, 8)
UKS_STUB(integrate_b3lyp_uks, 9)
UKS_STUB(integrate_wb97mv_uks, 10)
UKS_STUB(integrate_gqc_rxn3c_uks, 11)
#undef RKS_STUB
#undef UKS_STUB
HOST_XC_REGISTRY
namespace nlc {
XcIntegral integrate_vv10_rks(int,int,std::vector<double>&,int&,std::size_t,
                              std::vector<int>,int) { return {}; }
template<class... T> SpinXcIntegral integrate_vv10_uks(T&&...) { return {}; }
}
constexpr int cudaMemcpyDeviceToHost=1,cudaMemcpyHostToDevice=2;
struct Region { std::uintptr_t begin; std::size_t size; };
std::vector<Region> owned;
struct Copy { void* destination; const void* source; std::size_t bytes; };
std::vector<Copy> queued;
int cudaMemcpyAsync(void* dst,const void* src,std::size_t bytes,int kind,int) {
 if(kind==cudaMemcpyDeviceToHost) { std::memcpy(dst,src,bytes); return 0; }
 const auto address=reinterpret_cast<std::uintptr_t>(src);
 bool retained=false;
 for(auto region:owned) retained |= address>=region.begin &&
  address+bytes>=address && address+bytes<=region.begin+region.size;
 if(!retained) throw std::runtime_error("H2D source escapes plan-owned storage");
 queued.push_back({dst,src,bytes}); return 0;
}
int cudaStreamSynchronize(int) { return 0; }
void check(int status) { if(status) throw std::runtime_error("cuda error"); }
struct Owner {
 scf::ScfOptions options;
 DeviceXC* xc=nullptr;
 int* nonlocal_correlation=nullptr;
 int nonlocal_domain=0;
 int basis=0,grid=0,nonlocal_grid=0,stream=0;
 unsigned spins=1;
 std::uint32_t functional=0;
 std::size_t n=2,matrix=4,elements=4;
 struct { std::size_t tile_points=2; } xc_layout;
 struct { std::uint64_t xc_host_d2h_bytes=0,xc_host_h2d_bytes=0,
  xc_host_synchronizations=0,synchronizations=0; } movement;
 std::vector<double> host_xc_density=std::vector<double>(8),
  host_xc_alpha=std::vector<double>(4),host_xc_beta=std::vector<double>(4),
  host_xc_potential=std::vector<double>(8);
 std::array<double,3> host_xc_totals{};
 int host_xc_error=0;
 double d[8]{},p[8]{},t[3]{};
 int e=-9;
 double* density=d; double* tmp1=p; double* staged_xc_totals=t;
 int* staged_xc_error=&e;
 CudaXcView stage_xc(STAGE_BODY
};
int main() {
 for(unsigned spins:{1U,2U}) for(unsigned functional:{0U,1U,2U,3U,4U,5U}) {
  auto owner=std::make_unique<Owner>();
  owner->spins=spins; owner->elements=4*spins; owner->functional=functional;
  selected_route=-1;
  owned.clear(); queued.clear();
  owned.push_back({reinterpret_cast<std::uintptr_t>(owner.get()),sizeof(Owner)});
  owned.push_back({reinterpret_cast<std::uintptr_t>(owner->host_xc_potential.data()),
   owner->host_xc_potential.size()*sizeof(double)});
  try {
   const auto result=owner->stage_xc(7);
   const auto expected_route=static_cast<int>(functional+6*(spins-1));
   if(selected_route!=expected_route)
    throw std::runtime_error("wrong semilocal route");
   for(auto copy:queued) std::memcpy(copy.destination,copy.source,copy.bytes);
   if(result.generation!=7 || result.totals[0]!=2.5 || result.totals[1]!=1 ||
      result.totals[2]!=1 || *result.error!=0 || result.potential[0]!=3 ||
      (spins==2 && result.potential[4]!=4)) throw std::runtime_error("copy content");
   if(owner->movement.xc_host_h2d_bytes!=8*owner->elements+28)
    throw std::runtime_error("transfer accounting");
  } catch(const std::exception& e) { std::cerr<<e.what();return 1; }
 }
}
"""
    harness = harness.replace("STAGE_BODY", body).replace("HOST_XC_REGISTRY", registry)
    cpp, binary = tmp_path / "staging.cpp", tmp_path / "staging"
    cpp.write_text(harness)
    native_cxx.build_executable(
        [cpp],
        binary,
        compile_args=("-std=c++20", "-O2", f"-I{ROOT / 'src'}"),
        compile_timeout=30,
    )
    result = subprocess.run(
        [str(binary)], check=False, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
