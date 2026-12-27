"""Execute the exact stationary owner return paths with a queued host CUDA double.

Scientific children are isolated: this checks failure lifetime, retry publication,
and fence placement, not native numerical or GPU qualification.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

_ROOT = Path(__file__).resolve().parents[2]

_RUNTIME = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
using cudaStream_t = void*;
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorInvalidResourceHandle=1, cudaErrorUnknown=2, cudaErrorInvalidValue=3;
constexpr int cudaErrorNotSupported=4;
constexpr int cudaMemcpyDeviceToDevice=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2;
// The queued CUDA double supplies the types for the real transaction flags.
#include "dft/cuda_grid_geometry.hpp"
#include "dft/cuda_wb97mv_grid.hpp"
#include "response/cuda_cpks.hpp"
using generativeqc::dft::CudaGridGeometryCartesianView;
using generativeqc::dft::cuda_grid_cartesian_repair_exhausted;
using generativeqc::dft::cuda_grid_geometry_invalid;
using generativeqc::dft::cuda_grid_mixed_right_lanes;
using generativeqc::dft::cuda_grid_use_repair_placeholder;
namespace response = generativeqc::response;
response::CudaGmresReplay::~CudaGmresReplay() = default;
namespace q {
struct Task {const void* source; std::function<void()> run;};
std::vector<Task> pending;
int calls=0, fail=0, fences=0, launches=0, fail_launch=0, late_staging=0;
bool throw_compute=false, converge=true, reject=false;
enum class DenseFault { repair, upstream_repair, invalid_geometry, submission_with_repair,
                        repeated_repair, mixed_repair, mixed_upstream_repair,
                        separate_column_faults, upstream_with_bad_column,
                        upstream_with_nonfinite_input, upstream_with_nonfinite_column };
struct DenseProbe {
  double* output{};
  DenseFault fault{};
  unsigned attempts{};
  bool publication_queued{};
  bool clean_retry_start{true};
} dense;
constexpr double unpublished=27, cartesian_candidate=11, fallback_candidate=42;
bool all_equal(const double* output,double value){
return std::all_of(output,output+4,[=](double element){return element==value;});}
void reset() {if(!pending.empty())throw std::runtime_error("undrained work");
calls=fail=fences=launches=fail_launch=late_staging=0;
throw_compute=reject=false;converge=true;dense={};}
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
}
int cudaMemsetAsync(void* p,int v,std::size_t n,cudaStream_t){
if(++q::calls==q::fail)return 17;
q::pending.push_back({nullptr,[=]{std::memset(p,v,n);}});return 0;}
int cudaMemcpyAsync(void* p,const void* v,std::size_t n,int,cudaStream_t){
if(++q::calls==q::fail)return 17;
if(q::dense.output&&p==q::dense.output)q::dense.publication_queued=true;
q::pending.push_back({v,[=]{std::memcpy(p,v,n);}});return 0;}
int cudaStreamSynchronize(cudaStream_t){++q::fences;
auto tasks=std::move(q::pending);q::pending.clear();
for(auto& task:tasks)task.run();return ++q::calls==q::fail?17:0;}
int cudaGetLastError(){return ++q::launches==q::fail_launch?19:0;}
void check(int error){if(error)throw std::runtime_error("injected failure");}
std::size_t product(std::size_t a,std::size_t b){return a*b;}
namespace runtime::cuda_trace {
struct TraceShape{std::size_t batch,nao,naux;bool fp64,unused;};
struct TraceOperation{TraceOperation(const char*,cudaStream_t,TraceShape){}};
struct TraceRegion{TraceRegion(const char*,cudaStream_t){} void finish(){}};
void trace_counter(const char*,std::size_t){}
template<class Function> int trace_call(const char*,cudaStream_t,Function fn){return fn();}
}
constexpr int CUBLAS_STATUS_SUCCESS=0;
namespace generativeqc_tensor {
struct ColumnGemm{
void* handle;bool transpose_left,transpose_right;int rows,cols,inner;
const double *alpha,*left;int left_stride;const double* right;int right_stride;
const double* beta;double* output;int output_stride;};
int submit_column_gemm(const ColumnGemm&){throw std::runtime_error("unexpected BLAS call");}
struct BatchedColumnGemm{void* h;bool ta,tb;int m,n,k;const double* a;const double* A;int lda;long long sa;const double* B;int ldb;long long sb;const double* b;double* C;int ldc;long long sc;int count;};
int submit_column_batched_gemm(const BatchedColumnGemm&){throw std::runtime_error("unexpected BLAS call");}
}
void reduce_splitk_matrix(const double*,double*,std::size_t,int){q::pending.push_back({nullptr,[]{}});}
const char* rhs_failure_reason(int){return "invalid upstream RHS";}
// Instrument staging destruction without dereferencing storage after its lifetime.
template<class T>struct TrackedVector:std::vector<T>{
using std::vector<T>::vector;
~TrackedVector(){for(auto& task:q::pending)if(task.source==this->data()){
++q::late_staging;task.run=[]{};}}};
namespace maps {
unsigned blocks(std::size_t n){return unsigned(n);}
int launch_hvp(std::size_t coordinates, const double*, const double*, const double*, const double*,
               const double*, const double* xc, const double*, double* candidate, void*,
               std::size_t, const int*, cudaStream_t stream) {
  return cudaMemcpyAsync(candidate, xc, coordinates * sizeof(double), cudaMemcpyDeviceToDevice,
                         stream);
}
}
void unit(double* p,std::size_t n,std::size_t i){
q::pending.push_back({nullptr,[=]{std::fill(p,p+n,0);p[i]=1;}});}
struct DenseAssemblyAudit{
std::size_t completed;int failed;response::CudaCpksDenseReceipt cpks;};
void store_column(const double* p,std::size_t n,std::size_t i,const int* status,
double* out,DenseAssemblyAudit* audit){
q::pending.push_back({p,[=]{if(*status){audit->failed|=*status;return;}
++audit->completed;for(std::size_t j=0;j<n;++j)out[j*n+i]=p[j];}});}
namespace core {constexpr int kCartesianBasis=1;}
void symmetric(const double*,std::size_t,double,double,int*){
q::pending.push_back({nullptr,[]{}});}
void join_grid_column_status_now(int*, unsigned);
void join_grid_column_status(int* status, unsigned lanes) {
  q::pending.push_back({status,[=]{join_grid_column_status_now(status, lanes);}});
}
struct GridProvider {
  static constexpr std::size_t coordinates = 2;
  int stage_private_cartesian_mixed(CudaGridGeometryCartesianView& motion, void* workspace,
                                    std::size_t, unsigned lane, unsigned, int*,
                                    cudaStream_t stream) {
    static constexpr double columns[][coordinates]{{1, 2}, {2, 3}};
    auto* staged = static_cast<double*>(workspace) + lane * coordinates;
    motion.weights = staged;
    return cudaMemcpyAsync(staged, columns[motion.right], sizeof(columns[0]),
                           cudaMemcpyDeviceToDevice, stream);
  }
  int enqueue_private_cartesian_mixed_batch(const CudaGridGeometryCartesianView* motion,
                                            unsigned lanes, unsigned, void*, std::size_t,
                                            bool, double* output, int*, cudaStream_t stream) {
    return cudaMemcpyAsync(output, motion[0].weights, lanes * coordinates * sizeof(double),
                           cudaMemcpyDeviceToDevice, stream);
  }
};
enum class CudaKsWb97mvHessianStatus{failed,response_not_converged,converged};
enum class CudaKsWb97mvHessianMode{action_only,dense_and_action,dense_only};
struct CudaKsWb97mvHessianResult{
CudaKsWb97mvHessianStatus status=CudaKsWb97mvHessianStatus::failed;
const char* failure_check{};
std::size_t completed_directions{};
response::CudaCpksResult response;
bool converged()const{return status==CudaKsWb97mvHessianStatus::converged;}};
struct Atom{int atomic_number{1};std::array<double,3> position{};double ionic_charge()const{return 1;}};
struct Primary{struct System{std::vector<Atom> atoms{Atom{},Atom{}};
int basis_representation=core::kCartesianBasis;} value;
const System& system(){return value;}
struct Strategy{struct{struct{bool present{};}exchange;}spec;};
Strategy strategy(){return {};}};
enum class Correction {none, d3, d4};
struct D4Correction {int profile()const{return 0;}};
namespace dispersion {
inline const double table[]{1};
struct D4Tables {
const double *elements{table}, *references{table}, *reference_c6{table};
std::size_t element_count{1}, reference_count{1}, reference_c6_count{1};};
struct ChargeTables {const double *elements{table}, *charge_elements{table};std::size_t element_count{1};};
D4Tables eeq_d4_host_tables(int){return {};}
ChargeTables eeq2019_host_tables(){return {};}
}
struct Owner{
cudaStream_t stream=nullptr;double storage[48]{};void* arena=storage;
std::size_t bytes=sizeof(storage),direction=0,candidate=2,complete=4,status_offset=10,
coordinates=2,charges=12,pair_atoms=14,pairs=1,correction_geometry=16,
d4_numbers=22,d4_elements=24,d4_references=25,d4_c6=26,eeq_parameters=27,dense_audit_offset=32;
CudaKsWb97mvHessianMode mode{CudaKsWb97mvHessianMode::dense_and_action};
struct{struct{struct{bool nonlocal_grid{};}model;}identity;}expected;
struct Geometry{int admit_actions(std::size_t){return 0;}}geometry,vv10_geometry;
struct{bool d3{};std::optional<D4Correction> d4;}corrections;
dispersion::D4Tables d4_tables;
dispersion::ChargeTables eeq_tables;
bool has_df{},has_ecp{},has_exact{},operator_matrix{},cpks_factor{};
std::size_t panels{2};
double *xc_relaxation{},*df_relaxation{};
struct{void* handle(){return nullptr;}}xc_relaxation_blas;
struct{struct Shape{std::size_t nao{2},naux{};};Shape shape()const{return {};}}grid_reference;
struct{decltype(grid_reference) nuclear; double* packed_relaxation{}; std::size_t packed_elements{};}full_df, range_df;
struct{unsigned spins{1};}frame;
struct{Primary* primary;void* correction{};}fock;Primary primary;
struct{void collect_dense(const response::CudaCpksDenseReceipt&) {}}cpks_operator;
struct Induced{
Owner* owner;
struct Work{std::size_t resident_pair_bytes{},resident_source_evaluations{},direct_projection_products{};};
Work work()const{return {};}
int collect_work(){
double receipt{};
const auto e=cudaMemcpyAsync(&receipt,owner->at(owner->candidate),sizeof(receipt),
cudaMemcpyDeviceToHost,owner->stream);
const auto completed=cudaStreamSynchronize(owner->stream);
return e?e:completed;}}
induced{this};
struct{double symmetry_absolute_tolerance=1e-7,symmetry_relative_tolerance=1e-7;
struct{response::CudaCpksResidentPrecision resident_precision{};
struct{std::size_t max_iterations{20};}gmres;}cpks;}options;
struct{unsigned published_hvps=0,published_hessians=0,completed_directions=0,cpks_strict_iterations=0;}receipt;
/* grid wave members */
GridProvider grid;
std::vector<double> grid_batch_storage;
double staged_vectors[7 * GridProvider::coordinates]{};
double* vector(std::size_t slot) { return staged_vectors + slot * coordinates; }
std::size_t extents() const { return coordinates; }
std::size_t map_offset{}, map_bytes{};
void enable_grid_batch() {
  cpks_factor = true;  // Select the eager dense path.
  grid_batch_capacity = 2;
  grid_batch_bytes = grid_batch_capacity * coordinates * sizeof(double);
  grid_batch_storage.resize(grid_batch_bytes / sizeof(double) +
                            8 * grid_batch_capacity * coordinates + cuda_grid_mixed_right_lanes + 1);
  grid_batch = grid_batch_storage.data();
}
Owner(){fock.primary=&primary;}
template<class T=double>T* at(std::size_t p){return reinterpret_cast<T*>(storage+p);}
int admit(const double*,double*,bool dense,cudaStream_t){
if(dense&&q::dense.output&&++q::dense.attempts>1){
  // Check at the transaction boundary, before the retry can fence old work
  // or overwrite a prematurely published matrix.
  q::dense.clean_retry_start=q::pending.empty()&&!q::dense.publication_queued&&
      q::all_equal(q::dense.output,q::unpublished);
  if(!q::dense.clean_retry_start||q::dense.attempts>2)return cudaErrorInvalidValue;
}
return q::reject?23:0;}
int prepare_frozen_sources(){return 0;}
int compute(CudaKsWb97mvHessianResult& result,bool dense=false,std::size_t column=0,
response::CudaCpksDenseReplay* replay=nullptr,bool allow_cartesian_column=true,
bool* repair_exhausted=nullptr,GridWave* wave=nullptr){
if(q::throw_compute)throw std::runtime_error("child exception");
auto error=cudaMemsetAsync(at<int>(status_offset),0,sizeof(int),stream);if(error)return error;
error=cudaMemsetAsync(at(candidate),0,2*sizeof(double),stream);if(error)return error;
const bool probing=dense&&q::dense.output;
const auto fault=q::dense.fault;
// Most cases leave a completed private first column; the separate-column cases
// instead inject an independent geometry failure before the repair exhaustion.
const bool first_column=probing&&allow_cartesian_column&&column==0;
const bool bad_first=first_column&&
    (fault==q::DenseFault::separate_column_faults||fault==q::DenseFault::upstream_with_bad_column);
const bool inject=probing&&column==1&&
    (allow_cartesian_column||fault==q::DenseFault::repeated_repair);
int flags=bad_first?cuda_grid_geometry_invalid:0;
if(inject){
  flags=fault==q::DenseFault::invalid_geometry?cuda_grid_geometry_invalid:
      cuda_grid_cartesian_repair_exhausted;
  if(fault==q::DenseFault::mixed_repair||fault==q::DenseFault::mixed_upstream_repair)
    flags|=cuda_grid_geometry_invalid;
}
if(probing){
  auto* values=at(candidate);
  const double value=allow_cartesian_column?q::cartesian_candidate:q::fallback_candidate;
  q::pending.push_back({nullptr,[=]{std::fill_n(values,2,value);}});
}
if(replay){
  auto* status=replay->column_status;
  auto* audit=replay->receipt;
  const bool upstream=inject&&(fault==q::DenseFault::upstream_repair||
                               fault==q::DenseFault::mixed_upstream_repair||
                               fault==q::DenseFault::upstream_with_bad_column||
                               fault==q::DenseFault::upstream_with_nonfinite_input||
                               fault==q::DenseFault::upstream_with_nonfinite_column||
                               fault==q::DenseFault::submission_with_repair);
  q::pending.push_back({nullptr,[=]{
    *status=flags;
    if(audit->failure==response::CudaCpksStatus::running){
      audit->last.code=int(response::CudaGmresStatus::converged);
      if(upstream||!q::converge){
        // Model the grid-to-RHS producer and finite gate, then OR the same two
        // status words as the real CPKS receipt (before setting its marker).
        const double xc=upstream&&!cuda_grid_use_repair_placeholder(flags)?NAN:0.0;
        const int detail=upstream?flags:0;
        if(!std::isfinite(xc)||fault==q::DenseFault::upstream_with_nonfinite_input)*status=1;
        audit->upstream_flags=*status|detail;
        audit->failure=response::CudaCpksStatus::linear_solve_failed;
      }
    }
    if(upstream||!q::converge)*status|=response::cuda_cpks_dense_column_rejected;
    if(first_column&&fault==q::DenseFault::upstream_with_nonfinite_column)*status|=1;
  }});
  // A submission error takes precedence even if already queued work reports
  // exhaustion and both failures would otherwise return InvalidValue.
  if(inject&&fault==q::DenseFault::submission_with_repair)return cudaErrorInvalidValue;
  result.status=CudaKsWb97mvHessianStatus::converged;return 0;
}
if (wave && !q::converge) return cudaSuccess;
CudaGridGeometryCartesianView cartesian_column{};
if (wave) {
  cartesian_column.right = column;
  cartesian_column.weights = at(direction);
  auto* status = at<int>(status_offset);
  q::pending.push_back({nullptr,[=]{*status=flags;}});
}
auto nuclear = [] { return cudaSuccess; };
/* stage grid wave */
if(flags){
  if(repair_exhausted&&flags==cuda_grid_cartesian_repair_exhausted)*repair_exhausted=true;
  return cudaErrorInvalidValue;
}
if(!q::converge){result.status=CudaKsWb97mvHessianStatus::response_not_converged;return 0;}
error=cudaStreamSynchronize(stream);if(!error)result.status=CudaKsWb97mvHessianStatus::converged;
return error;}
int gate(){return cudaStreamSynchronize(stream);}int authenticate(){return 0;}
};
struct CudaKsWb97mvHessian{
using Impl=Owner;
std::unique_ptr<Owner> impl_=std::make_unique<Owner>();
int apply(const double*,double*,cudaStream_t,CudaKsWb97mvHessianResult&)noexcept;
int hessian(double*,cudaStream_t,CudaKsWb97mvHessianResult&)noexcept;
private:
int hessian_attempt(double*,cudaStream_t,CudaKsWb97mvHessianResult&,bool,bool&)noexcept;
};
"""

_MAIN = r"""
void check_dense_retry(cudaStream_t stream,bool deferred,q::DenseFault fault,
                       unsigned expected_attempts,bool publishes,unsigned completed=1,
                       bool batched=false){
  q::reset();
  CudaKsWb97mvHessian owner;
  owner.impl_->stream=stream;
  owner.impl_->has_df=!deferred;
  if (batched) {
    owner.impl_->has_df = false;
    owner.impl_->enable_grid_batch();
  }
  double output[4];
  std::fill_n(output,4,q::unpublished);
  q::dense.output=output;
  q::dense.fault=fault;
  CudaKsWb97mvHessianResult result;
  const auto error=owner.hessian(output,stream,result);
  q::require(q::dense.clean_retry_start,"retry started before drain or after publication");
  q::require(q::dense.attempts==expected_attempts,"wrong number of dense attempts");
  q::require(q::pending.empty(),"dense attempt retained queued work");
  q::require(error==(publishes?cudaSuccess:cudaErrorInvalidValue)&&result.converged()==publishes,
             "dense attempt returned the wrong terminal status");
  q::require(q::all_equal(output,publishes?q::fallback_candidate:q::unpublished),
             "dense attempt exposed a rejected candidate");
  const auto& receipt=owner.impl_->receipt;
  q::require(q::dense.publication_queued==publishes&&receipt.published_hessians==unsigned(publishes),
             "dense attempt counted or queued an invalid publication");
  q::require(result.completed_directions==(publishes?2:completed)&&
             receipt.completed_directions==result.completed_directions,
             "dense receipt did not count only terminal directions");
}
int main(){try{
int controls=0;
for(auto stream:{static_cast<void*>(nullptr),reinterpret_cast<void*>(8)}){
for(int mode:{0,1,2,3}){
const bool full=mode!=0,deferred=mode==2,batched=mode==3;
q::reset();CudaKsWb97mvHessian owner;owner.impl_->stream=stream;
owner.impl_->has_df=!deferred&&!batched;
if (batched) owner.impl_->enable_grid_batch();
double input[2]{1,2},output[4]{27,27,27,27};CudaKsWb97mvHessianResult result;
auto run=[&]{return full?owner.hessian(output,stream,result):owner.apply(input,output,stream,result);};
q::require(run()==0&&result.converged()&&q::pending.empty(),"valid action");
q::require(q::fences==(full&&!deferred&&!batched?5:3),"extra successful-path fence");
if (batched) {
  const double expected[]{1, 2, 2, 3};
  q::require(std::equal(output, output + 4, expected), "batch did not assemble both columns");
}
const int calls=q::calls,launches=q::launches;
const auto prior_hvps=owner.impl_->receipt.published_hvps,
prior_hessians=owner.impl_->receipt.published_hessians;
for(int failure=1;failure<=calls;++failure){q::reset();q::fail=failure;
std::fill(output,output+4,27);auto e=run();
q::require(e!=0,"injected API failure was hidden");
q::require(q::pending.empty(),"failure retained borrowed work");
if (batched && failure < calls)
  q::require(q::all_equal(output, q::unpublished), "batch failure exposed a private column");
q::require(owner.impl_->receipt.published_hvps==prior_hvps&&
owner.impl_->receipt.published_hessians==prior_hessians,"failed publication counted");++controls;}
for(int failure=1;failure<=launches;++failure){q::reset();q::fail_launch=failure;
std::fill(output,output+4,27);q::require(run()==19,"launch error changed");
q::require(q::pending.empty(),"launch failure retained work");
q::require(std::all_of(output,output+4,[](double x){return x==27;}),"early output changed");++controls;}
for(bool exception:{false,true}){q::reset();q::throw_compute=exception;q::converge=false;
std::fill(output,output+4,27);const auto e=run();
q::require(e==(exception?cudaErrorUnknown:0)&&!result.converged(),"child status changed");
q::require(q::pending.empty(),"child failure retained work");
q::require(std::all_of(output,output+4,[](double x){return x==27;}),"rejected output changed");++controls;}
q::reset();q::reject=true;q::require(run()==23&&q::fences==0&&q::calls==0,"admission queued work");++controls;
}
for(bool deferred:{false,true}){
  check_dense_retry(stream,deferred,q::DenseFault::repair,2,true);
  check_dense_retry(stream,deferred,q::DenseFault::invalid_geometry,1,false);
  check_dense_retry(stream,deferred,q::DenseFault::repeated_repair,2,false);
  check_dense_retry(stream,deferred,q::DenseFault::mixed_repair,1,false);
  controls+=4;
}
check_dense_retry(stream,true,q::DenseFault::upstream_repair,2,true);
check_dense_retry(stream,true,q::DenseFault::submission_with_repair,1,false);
check_dense_retry(stream,true,q::DenseFault::mixed_upstream_repair,1,false);
check_dense_retry(stream,true,q::DenseFault::separate_column_faults,1,false,0);
check_dense_retry(stream,true,q::DenseFault::upstream_with_bad_column,1,false,0);
check_dense_retry(stream,true,q::DenseFault::upstream_with_nonfinite_input,1,false);
check_dense_retry(stream,true,q::DenseFault::upstream_with_nonfinite_column,1,false,0);
controls+=7;
check_dense_retry(stream,false,q::DenseFault::repair,2,true,0,true);
check_dense_retry(stream,false,q::DenseFault::separate_column_faults,1,false,0,true);
controls+=2;
{
q::reset();CudaKsWb97mvHessian owner;owner.impl_->stream=stream;
double input[2]{1,2},output[4]{27,27,27,27};CudaKsWb97mvHessianResult result;
owner.impl_->mode=CudaKsWb97mvHessianMode::dense_only;
q::require(owner.apply(input,output,stream,result)==cudaErrorInvalidResourceHandle&&
!result.converged()&&q::calls==0&&output[0]==27&&output[1]==27,"dense-only action admitted");
q::require(owner.hessian(output,stream,result)==0&&result.converged(),"dense-only matrix refused");
q::reset();owner.impl_->mode=CudaKsWb97mvHessianMode::action_only;
q::require(owner.hessian(output,stream,result)==cudaErrorInvalidResourceHandle&&q::calls==0,
"action-only matrix admitted");
q::require(owner.apply(input,output,stream,result)==0&&result.converged(),"action-only HVP refused");
}
for(auto correction:{Correction::none,Correction::d3,Correction::d4}){
q::reset();q::require(prepare_upload(stream,correction)==0,"valid upload");
q::require(q::pending.empty()&&q::late_staging==0,"successful upload retained work");
q::require(q::fences==(correction==Correction::none?1:2),"extra successful upload fence");
const int uploads=q::calls;
for(int failure=1;failure<=uploads;++failure){q::reset();q::fail=failure;
q::require(prepare_upload(stream,correction)!=0,"upload error was hidden");
q::require(q::pending.empty()&&q::late_staging==0,"staging died before drain");++controls;}
}
}
std::cout<<"PASS queued lifetime controls="<<controls<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
"""


def _translation_unit(source: str) -> str:
    guard = ""
    if "struct DrainOnFailure {" in source:
        start = source.index("struct DrainOnFailure {")
        guard = source[start : source.index("\n};", start) + 3]
    start = source.index("cudaError_t CudaKsWb97mvHessian::apply(")
    methods = source[start : source.index("CudaKsWb97mvHessianWork ", start)]
    # Only CUDA launch syntax is removed; integer arguments and method bodies stay.
    methods = re.sub(r"<<<.*?>>>", "", methods, flags=re.DOTALL)
    # Keep the production batch submission and assembly in the same queue as
    # the outer Hessian transaction. Only the scientific providers are doubled.
    start = source.index("  struct GridWave {")
    wave = source[start : source.index("  std::size_t bytes{}, remaining{}", start)]
    start = source.index("  double* grid_batch_vectors()")
    finish = source[start : source.index("  cudaError_t compute(", start)]
    finish = re.sub(r"<<<.*?>>>", "", finish, flags=re.DOTALL)
    start = source.index("    if (wave && cartesian_column.weights)")
    stage = source[start : source.index("    if (cartesian_column.weights &&", start)]
    start = source.index("__global__ void join_grid_column_status(")
    join = source[start : source.index("\n}", start) + 2].replace(
        "__global__ void join_grid_column_status(", "void join_grid_column_status_now("
    )
    runtime = _RUNTIME.replace("/* grid wave members */", wave + finish).replace(
        "/* stage grid wave */", stage
    )
    start = source.index("    std::vector<double> charges;")
    uploads = source[start : source.index("    check(owner->geometry.prepare", start)]
    uploads = uploads.replace("std::vector<double>", "TrackedVector<double>")
    uploads = uploads.replace("std::vector<std::size_t>", "TrackedVector<std::size_t>")
    uploads = uploads.replace(
        "std::vector<std::int32_t>", "TrackedVector<std::int32_t>"
    )
    prepare = (
        "int prepare_upload(cudaStream_t stream,Correction correction){Owner value;auto* owner=&value;"
        "owner->corrections.d3=correction==Correction::d3;"
        "if(correction==Correction::d4)owner->corrections.d4.emplace();"
        "owner->stream=stream;struct{std::size_t atoms=2;}shape;try{"
        + uploads
        + "return 0;}catch(...){return 17;}}\n"
    )
    return runtime + join + "\n" + guard + methods + prepare + _MAIN


def test_stationary_failure_paths_drain_borrows(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    source = (_ROOT / "src/dft/cuda_ks_wb97mv_hessian.cu").read_text()
    fixture = tmp_path / "stationary_lifetime.cpp"
    fixture.write_text(_translation_unit(source))
    # The queued CUDA double already supplies the runtime types used by the
    # real geometry header. Resolve its CUDA include without needing a toolkit.
    (tmp_path / "cuda_runtime_api.h").touch()
    executable = native_cxx.build_executable(
        [fixture],
        tmp_path / "stationary_lifetime",
        compile_args=(
            "-std=c++20",
            "-O0",
            f"-I{tmp_path}",
            f"-I{_ROOT / 'src'}",
            f"-I{_ROOT / 'include'}",
        ),
    )
    result = subprocess.run(
        [str(executable)], capture_output=True, text=True, check=False, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS queued lifetime controls=" in result.stdout


def test_transition_projection_rejects_unsupported_selectors(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    source = (_ROOT / "src/dft/cuda_wb97mv_grid.cu").read_text()
    start = source.index("unsigned CudaWb97mvGridResponse::transition_axes()")
    end = source.index("\n}", start) + 2
    fixture = tmp_path / "transition_axes.cpp"
    fixture.write_text(
        r"""
#include <cassert>
#include "dft/semilocal_family.hpp"
using namespace generativeqc::dft;
constexpr auto kTestM062X = std::uint32_t{0x201c2};
constexpr auto kTestMN15 = std::uint32_t{0x2010c};
constexpr std::uint32_t cuda_split_hybrid_variational_domain(std::uint32_t code) noexcept {
  if (code == kTestM062X) return 1U;
  if (code == kTestMN15) return 2U;
  return 0U;
}
struct CudaWb97mvGridResponse {
  struct {
    std::uint32_t functional_code;
    bool nonlocal{};
    bool includes_nonlocal() const noexcept { return nonlocal; }
  } options_;
  unsigned fixed_point_axes_;
  unsigned transition_axes() const noexcept;
};
"""
        + source[start:end]
        + r"""
int main() {
  const auto axes = [](std::uint32_t code, unsigned count, bool nonlocal = false) {
    return CudaWb97mvGridResponse{{code, nonlocal}, count}.transition_axes();
  };
  // Enabled variational split-hybrid selectors use the 5-axis stationary transition path.
  assert(axes(kTestM062X, 0) == 0 && axes(kTestM062X, 4) == 0 && axes(kTestM062X, 5) == 5);
  assert(axes(kTestMN15, 0) == 0 && axes(kTestMN15, 4) == 0 && axes(kTestMN15, 5) == 5);
  // Unknown generated selectors remain rejected.
  constexpr auto unknown_selector = std::uint32_t{0x2ffff};
  assert(axes(unknown_selector, 4) == 0 && axes(unknown_selector, 5) == 0);
  assert(axes(semilocal_family_code(SemilocalFamily::Lda), 4) == 4);
  assert(axes(semilocal_family_code(SemilocalFamily::Lda), 5) == 0);
  assert(axes(semilocal_family_code(SemilocalFamily::Wb97mv), 4) == 0);
  assert(axes(semilocal_family_code(SemilocalFamily::Pbe), 4) == 4);
  assert(axes(semilocal_family_code(SemilocalFamily::B3lyp), 4) == 4);
  assert(axes(semilocal_family_code(SemilocalFamily::R2scan), 4) == 0);
  assert(axes(semilocal_family_code(SemilocalFamily::R2scan), 5) == 5);
  // Nonlocal r2SCAN+rVV10 stays outside the wide-grid transition path.
  assert(axes(semilocal_family_code(SemilocalFamily::R2scan), 5, true) == 0);
}
"""
    )
    executable = native_cxx.build_executable(
        [fixture],
        tmp_path / "transition_axes",
        compile_args=("-std=c++20", "-O0", f"-I{_ROOT / 'src'}"),
    )
    subprocess.run([str(executable)], check=True, timeout=30)
