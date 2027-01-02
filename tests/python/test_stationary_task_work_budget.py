"""Execute native host admission with CUDA side effects explicitly stubbed out."""

import re
import subprocess
import typing
from pathlib import Path

import pytest

if typing.TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def _host_becke_dependencies() -> str:
    """Keep extracted owners bound to the real generated representation and policy."""
    from generativeqc_compiler.xc.becke_scaled_products import emit_binary_scaled_becke
    from generativeqc_compiler.xc.grid_native import (
        emit_grid_adjoint,
        emit_grid_partials,
    )
    from generativeqc_compiler.xc.grid_phased import emit_phased_becke

    return (
        "#include <cstdlib>\n"
        + '#include "'
        + (ROOT / "src/dft/becke_scaled_policy.hpp").as_posix()
        + '"\n'
        + emit_grid_adjoint()
        + emit_grid_partials()
        + emit_phased_becke()
        + emit_binary_scaled_becke()
    )


def _block(source: str, marker: str) -> str:
    start = source.index(marker)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if not depth:
                return source[start : index + 1]
    raise AssertionError(f"unterminated native block: {marker}")


@pytest.mark.parametrize("method", ("PBE", "PBE0"))
def test_native_task_budget_is_per_page_not_cumulative(
    tmp_path: Path, method: str, native_cxx: "NativeCxx"
) -> None:
    header = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text()
    pieces = [
        _block(header, "struct Owner {") + ";",
        "template <class F>\n" + _block(header, "int guarded("),
        _block(header, "void check("),
        _block(header, "void discard_geometry("),
    ]
    launches = 0
    for name in ("stationary_reset", "stationary_tasks", "stationary_nuclear"):
        body, count = re.subn(
            r"\b\w+<<<.*?>>>\(.*?\);",
            "/* CUDA kernel execution is outside this host-admission test. */",
            _block(header, f"int {name}("),
            flags=re.DOTALL,
        )
        launches += count
        pieces.append(body)
    assert launches == 4
    source = tmp_path / "admission.cpp"
    from generativeqc_compiler.method import resolve_method
    from generativeqc_compiler.method.stationary_cuda import _runtime_layout_cuda
    from generativeqc_compiler.method.stationary_gradient import (
        SCF_POINT_MODEL,
        StationaryGradientPlan,
        StationaryMeanField,
    )

    plan = StationaryGradientPlan(
        resolve_method(method), StationaryMeanField(SCF_POINT_MODEL)
    )
    layout = _runtime_layout_cuda(plan).replace("__host__ __device__", "")
    source.write_text(
        _host_becke_dependencies()
        + PREAMBLE
        + layout
        + "using namespace generativeqc_stationary_cuda;\n"
        + "\n".join(pieces)
        + MAIN
    )
    binary = tmp_path / "admission"
    native_cxx.build_executable(
        [source], binary, compile_args=["-std=c++17", "-O2"], compile_timeout=60
    )
    result = subprocess.run(
        [str(binary)], check=False, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_task_metrics_are_reported_per_execution() -> None:
    from generativeqc import _stationary_cuda_prepared as runtime

    before = {
        "owned_device_bytes": 1024,
        "h2d_bytes": 100,
        "d2h_bytes": 20,
        "launches": 8,
        "primitive_records": 50,
        "xc_points": 11,
        "grid_pair_visits": 17,
        "task_descriptors": 9,
        "task_batches": 3,
        "center_geometry_bytes": 144,
        "center_distance_evaluations": 3,
        "center_geometry_preparations": 1,
        "becke_pair_state_evaluations": 18,
        "becke_threads_per_point": 32,
        "becke_shared_bytes": 4240,
        "phased_becke_bytes": 4096,
        "phased_becke_batches": 4,
    }
    after = {
        "owned_device_bytes": 1024,
        "h2d_bytes": 140,
        "d2h_bytes": 28,
        "launches": 12,
        "primitive_records": 67,
        "xc_points": 16,
        "grid_pair_visits": 29,
        "task_descriptors": 14,
        "task_batches": 5,
        "center_geometry_bytes": 144,
        "center_distance_evaluations": 6,
        "center_geometry_preparations": 2,
        "becke_pair_state_evaluations": 39,
        "becke_threads_per_point": 32,
        "becke_shared_bytes": 4240,
        "phased_becke_bytes": 4096,
        "phased_becke_batches": 7,
    }

    delta = runtime._metric_delta(after, before)

    assert delta["task_descriptors"] == 5
    assert delta["task_batches"] == 2
    assert delta["primitive_records"] == 17
    assert delta["owned_device_bytes"] == 1024
    assert delta["center_geometry_bytes"] == 144
    assert delta["center_distance_evaluations"] == 3
    assert delta["center_geometry_preparations"] == 1
    assert delta["becke_pair_state_evaluations"] == 21
    assert delta["becke_threads_per_point"] == 32
    assert delta["becke_shared_bytes"] == 4240
    assert delta["phased_becke_bytes"] == 4096
    assert delta["phased_becke_batches"] == 3
    del after["phased_becke_batches"]
    assert "phased_becke_batches" not in runtime._metric_delta(after, before)


def test_becke_delta_preserves_optional_abi_and_differences_every_phase() -> None:
    from generativeqc import _stationary_cuda_policies as policies
    from generativeqc import _stationary_cuda_prepared as prepared

    required = dict.fromkeys(
        (
            "h2d_bytes",
            "d2h_bytes",
            "launches",
            "primitive_records",
            "xc_points",
            "grid_pair_visits",
            "task_descriptors",
            "task_batches",
        ),
        0,
    )
    before = {**required, **dict.fromkeys(policies._BECKE_PHASE_COUNTER_NAMES, 3)}
    after = {**required, **dict.fromkeys(policies._BECKE_PHASE_COUNTER_NAMES, 11)}
    before["becke_phase_ms"] = dict.fromkeys(policies._BECKE_PHASE_NAMES, 0.25)
    after["becke_phase_ms"] = dict.fromkeys(policies._BECKE_PHASE_NAMES, 0.75)
    after["becke_primitive_selected"] = 1
    delta = prepared._metric_delta(after, before)
    assert all(delta[name] == 8 for name in policies._BECKE_PHASE_COUNTER_NAMES)
    assert delta["becke_phase_ms"] == dict.fromkeys(policies._BECKE_PHASE_NAMES, 0.5)
    assert delta["becke_primitive_selected"] == 1
    assert prepared._metric_delta(required, required) == required


@pytest.mark.parametrize("abi", [False, True])
@pytest.mark.parametrize("profiled", [False, True])
def test_becke_metric_abi_is_optional_and_reports_profile_state(
    abi: bool, profiled: bool
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from generativeqc import _stationary_cuda_policies as policies
    from generativeqc import _stationary_cuda_sources as sources

    from benchmarks.dft_force_components import BECKE_PHASES

    assert BECKE_PHASES == policies._BECKE_PHASE_NAMES
    owner = object.__new__(sources._CudaSources)
    owner.handle = None
    owner.profile_device = profiled
    owner.library = SimpleNamespace(
        stationary_metrics=Mock(return_value=0),
        stationary_profile_metrics=Mock(return_value=0),
    )
    if abi:

        def counters(_handle: object, output: typing.Any, count: int) -> int:
            assert count == 17
            for index in range(count):
                output[index] = index + 1
            return 0

        def times(_handle: object, output: typing.Any, count: int) -> int:
            assert count == 7
            for index in range(count):
                output[index] = index + 0.5
            return 0

        owner.library.stationary_becke_phase_metrics_v1 = Mock(side_effect=counters)
        owner.library.stationary_becke_phase_profile_v1 = Mock(side_effect=times)
    metrics = owner.metrics()
    assert metrics["becke_phase_profile_supported"] is abi
    assert metrics["becke_phase_profile_enabled"] is (abi and profiled)
    if abi:
        assert tuple(
            metrics[name] for name in policies._BECKE_PHASE_COUNTER_NAMES
        ) == tuple(range(1, 18))
        assert metrics["becke_phase_ms"] == {
            name: index + 0.5 for index, name in enumerate(BECKE_PHASES)
        }
    else:
        assert "becke_phase_ms" not in metrics
        assert "becke_phase_batches" not in metrics


PREAMBLE = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>
#include <stdexcept>
using std::size_t;
struct DeviceAllocationError : std::runtime_error { using std::runtime_error::runtime_error; };
struct DeviceRuntimeError : std::runtime_error { using std::runtime_error::runtime_error; };
namespace generativeqc_stationary_cuda {}
namespace generativeqc::runtime {
template <class Element> struct OwnedCudaBuffer {
  explicit operator bool() const { return false; }
};
}
constexpr size_t task_stride=9;
using cudaEvent_t = void*;
using cudaStream_t = void*;
struct Context { void* stream{}; int* error{}; void check_device() {} };
void error_text(char* out,size_t size,const char* message) {
  if(out && size) std::snprintf(out,size,"%s",message);
}
void cuda_check(int) {}
int cudaMemsetAsync(void*,int,size_t,void*) { return 0; }
int cudaStreamSynchronize(void*) { return 0; }
bool fail_finish=false;
template<class T> void profile_record(T&,cudaEvent_t,void*) {}
template<class T> void profile_elapsed(T&,double&,cudaEvent_t,cudaEvent_t) {}
template<class T, class... A> void upload(T&,A...) {}
template<class T> void drain_geometry(T&) {}
template<class T> void finished(T&,void*) {
  if(fail_finish) {fail_finish=false; throw std::runtime_error("injected completion failure");}
}
"""

MAIN = r"""
int main() {
  Owner p; p.atoms=2; p.aos=2; p.spin_blocks=1; p.task_capacity=1;
  p.max_page_primitive_work=16000000;
  p.topology_ready=true;
  double xyz[6]{0,0,0,1,0,0}, density[4]{}, weighted[4]{}, charges[1]{1}; char error[256]{};
  int64_t task[9]{0,0,2,-1,0,1,-1,-1,9000000};
  auto reset=[&](){return stationary_reset(&p,xyz,density,weighted,0,error,sizeof(error));};
  auto page=[&](){return stationary_tasks(&p,task,charges,1,error,sizeof(error));};
  p.geometry_pending=true;
  p.geometry_stream=reinterpret_cast<void*>(1);
  if(reset() || page() || page()) {
    std::fprintf(stderr,"legal bounded pages rejected: %s\n",error); return 1;
  }
  if(p.geometry_pending || p.geometry_stream || p.synchronizations!=1) return 17;
  if(p.primitive_count!=18000000) return 2;
  task[8]=16000001;
  if(page()==0 || !p.failed || p.primitive_count!=18000000) return 3;
  task[8]=3;
  if(reset()) return 4;
  fail_finish=true;
  if(page()==0 || !p.failed || p.primitive_count!=18000003) return 5;
  task[8]=9000000;
  if(reset() || page() || p.primitive_count!=27000003) return 6;
  if(reset()) return 7;
  for(int i=0;i<8;++i)
    if(stationary_nuclear(&p,0,0,1,1,1,error,sizeof(error))) return 8;
  if(p.primitive_count!=27000011) return 9;
  p.primitive_count=std::numeric_limits<uint64_t>::max()-1;
  if(reset()) return 10;
  task[8]=2;
  if(page()==0 || p.primitive_count!=std::numeric_limits<uint64_t>::max()-1) return 11;
  // Descriptor source IDs are signed 64-bit values. Narrowing before admission
  // would alias these invalid values to the valid one-electron source.
  p.primitive_count=0;
  task[8]=1;
  for(int64_t source : {int64_t(1)<<32, -(int64_t(1)<<32), int64_t(-1)}) {
    if(reset()) return 12;
    task[1]=source;
    if(page()==0 || !p.failed || p.primitive_count!=0) return 13;
  }
  p.failed=false;
  if(guarded(&p,error,sizeof(error),[]{throw DeviceAllocationError("device OOM");})!=2 || !p.failed)
    return 14;
  p.failed=false;
  if(guarded(&p,error,sizeof(error),[]{throw std::bad_alloc();})!=3 || !p.failed) return 15;
  p.failed=false;
  if(guarded(&p,error,sizeof(error),[]{throw DeviceRuntimeError("driver failure");})!=4 || !p.failed)
    return 16;
  p.failed=false;
  if(guarded(&p,error,sizeof(error),[]{throw std::range_error("invalid numerical source");})!=5 || !p.failed)
    return 17;
  p.failed=false;
  if(guarded(&p,error,sizeof(error),[]{throw std::invalid_argument("stale proof");})!=1 || !p.failed)
    return 18;
}
"""
