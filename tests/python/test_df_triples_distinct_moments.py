"""Exact occupied-source aliasing leaves the independent energy algebra intact."""

from __future__ import annotations

import ctypes as ct
import hashlib
import itertools
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generativeqc_compiler.cc.occupied_triples import PERMUTATIONS
from test_df_occupied_triples import case, reference

from tools.generate_df_occupied_triples import (
    cuda_source,
    fock_cuda_source,
    header,
    native_execution_header,
    response_cuda_source,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def emitted_probe(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Run actual emitted load/finite logic with one host lane, not CUDA timing."""
    compiler = shutil.which("c++")
    cache = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not cache:
        pytest.skip("C++ compiler and sccache or ccache required")
    subprocess.run([cache, "--version"], check=True, capture_output=True)
    directory = tmp_path_factory.mktemp("distinct-occupied-moments")
    generated = cuda_source()
    kernels = generated[
        generated.index("__global__ void tile_kernel") : generated.index(
            "void energy_tile"
        )
    ]
    response = response_cuda_source()
    start = response.index("__global__ void gap_response_node_1")
    end_match = re.search(r"  return \{[^}]+\};\n\}", response[start:])
    assert end_match is not None
    end = start + end_match.end()
    # Execute the actual emitted serial response with one host lane. Only the
    # CUDA launch syntax is adapted; guards, arguments and arithmetic stay live.
    gap = re.sub(
        r"(\w+)<<<generativeqc_tensor::blocks\(static_cast<generativeqc_tensor::I>\((.*?)\),256\),256,0,s.stream>>>\((.*?)\);",
        r"host_launch(\2, [&] { \1(\3); });",
        response[start:end],
    )
    assert "<<<" not in gap
    (directory / "generated_df_occupied_triples.hpp").write_text(header())
    source = directory / "probe.cpp"
    source.write_text(
        """#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include "generated_df_occupied_triples.hpp"
#define __global__
#define __shared__
struct Index { std::size_t x; };
static Index blockIdx{0},threadIdx{0},blockDim{1},gridDim{1};
inline void __syncthreads() {}
inline double __dadd_rn(double a,double b) { return a+b; }
inline int cudaGetLastError() { return 0; }
template<class F> void host_launch(std::size_t count,F call) {
  if (!count) throw std::runtime_error("zero-grid launch");
  call();
}
using std::isfinite;
inline int atomicCAS(int* pointer,int compare,int value) {
  const int previous=*pointer; if (previous==compare) *pointer=value; return previous;
}
namespace generativeqc_tensor {
inline void cuda_check(int) {}
inline double finite(double value,int* error,int code) {
  if (!std::isfinite(value)) atomicCAS(error,0,code); return value;
}
}
namespace generativeqc::cc::triples::generated_df {
"""
        + kernels
        + "struct GapCudaState { std::size_t o{},v{}; const double* bar_gap{}; double* response_arena{}; int* error{}; };\n"
        + gap
        + """}
extern "C" int gap_response(std::size_t v,const double* input,double* output,int* error) {
  using namespace generativeqc::cc::triples::generated_df;
  try {
    std::vector<double> arena(gap_response_serial_arena_elements(2,v),NAN);
    GapCudaState state{2,v,input,arena.data(),error};
    const auto result=run_gap_response(state);
    output[0]=result.bar_eps_i[0]; output[1]=result.bar_eps_j[0]; output[2]=result.bar_eps_k[0];
    std::copy_n(result.bar_eps_v,v,output+3);
    return 0;
  } catch (...) { return 1; }
}
extern "C" void sources(std::size_t first,std::size_t second,std::size_t third,unsigned* output) {
  const auto plan=generativeqc::cc::triples::generated_df::occupied_moment_sources(first,second,third);
  std::copy(plan.index,plan.index+6,output);
}
extern "C" double energy(bool aliases,std::size_t occupied_count,std::size_t virtual_count,
                        std::size_t first,std::size_t second,std::size_t third,
                        double degeneracy,const double* const* inputs,const double* moments,int* error) {
  using namespace generativeqc::cc::triples::generated_df;
  Inputs values{inputs[0],inputs[1],inputs[2],inputs[3],inputs[4],inputs[5],inputs[6],inputs[7],inputs[8]};
  double partial{};
  if (aliases)
    distinct_tile_kernel(occupied_count,virtual_count,first,second,third,degeneracy,1e-12,
                        values,moments,occupied_moment_sources(first,second,third),&partial,error);
  else
    tile_kernel(occupied_count,virtual_count,first,second,third,degeneracy,1e-12,values,moments,&partial,error);
  return partial;
}
"""
    )
    obj, library = directory / "probe.o", directory / "probe.so"
    subprocess.run(
        [
            cache,
            compiler,
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-I" + str(ROOT / "src"),
            "-I" + str(ROOT / "include"),
            "-c",
            str(source),
            "-o",
            str(obj),
        ],
        env={**os.environ, "CCACHE_BASEDIR": str(ROOT)},
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [compiler, "-shared", str(obj), "-o", str(library)],
        check=True,
        capture_output=True,
    )
    dll = ct.CDLL(str(library))
    pointer = ct.POINTER(ct.c_double)
    dll.gap_response.argtypes = [ct.c_size_t, pointer, pointer, ct.POINTER(ct.c_int)]
    dll.gap_response.restype = ct.c_int
    dll.sources.argtypes = [ct.c_size_t] * 3 + [ct.POINTER(ct.c_uint)]
    dll.sources.restype = None
    dll.energy.argtypes = (
        [ct.c_bool]
        + [ct.c_size_t] * 5
        + [ct.c_double, ct.POINTER(pointer), pointer, ct.POINTER(ct.c_int)]
    )
    dll.energy.restype = ct.c_double
    return dll


def _tiles(occupied_count: int) -> Iterator[tuple[int, int, int]]:
    for first in range(occupied_count):
        for second in range(first + 1):
            for third in range(second + 1):
                yield first, second, third


def _sources(probe: Any, occupied: tuple[int, int, int]) -> list[int]:
    result = (ct.c_uint * 6)()
    probe.sources(*occupied, result)
    return list(result)


def test_every_equality_pattern_selects_the_first_identical_physical_tuple(
    emitted_probe: Any,
) -> None:
    for occupied in itertools.product(range(4), repeat=3):
        orders = [tuple(occupied[axis] for axis in order) for order in PERMUTATIONS]
        actual = _sources(emitted_probe, occupied)
        assert actual == [orders.index(order) for order in orders]
        assert all(actual[source] == source for source in actual)
    for occupied_count in range(1, 10):
        assert (
            sum(
                len(set(_sources(emitted_probe, tile)))
                for tile in _tiles(occupied_count)
            )
            == occupied_count**3
        )


@pytest.mark.parametrize(
    "occupied_count,virtual_count,auxiliary_count",
    [(1, 3, 4), (2, 3, 4), (3, 2, 1), (3, 4, 4), (4, 3, 5)],
)
def test_actual_emitted_bindings_ignore_poisoned_duplicates_and_match_independent_energy(
    emitted_probe: Any, occupied_count: int, virtual_count: int, auxiliary_count: int
) -> None:
    inputs, ovvv = case(occupied_count, virtual_count, auxiliary_count)
    _, _, ovoo, _, _, _, t2, _, _ = inputs
    pointer = ct.POINTER(ct.c_double)
    input_pointers = (pointer * 9)(*(array.ctypes.data_as(pointer) for array in inputs))
    old_energy = alias_energy = 0.0
    for occupied in _tiles(occupied_count):
        moments = np.ascontiguousarray(
            [
                np.einsum(
                    "afb,cf->abc",
                    ovvv[occupied[order[0]]],
                    t2[occupied[order[2]], occupied[order[1]]],
                )
                - np.einsum(
                    "am,mbc->abc",
                    ovoo[occupied[order[0]], :, occupied[order[1]]],
                    t2[:, occupied[order[2]]],
                )
                for order in PERMUTATIONS
            ]
        )
        sources = _sources(emitted_probe, occupied)
        poisoned = moments.copy()
        for slot, canonical in enumerate(sources):
            if slot != canonical:
                poisoned[slot] = np.nan
        first, second, third = occupied
        degeneracy = (
            6 if first == third else 2 if first == second or second == third else 1
        )
        arguments = (
            occupied_count,
            virtual_count,
            *occupied,
            degeneracy,
            input_pointers,
        )
        error = ct.c_int()
        old = emitted_probe.energy(
            False, *arguments, moments.ctypes.data_as(pointer), ct.byref(error)
        )
        assert error.value == 0 and np.isfinite(old)
        actual = emitted_probe.energy(
            True, *arguments, poisoned.ctypes.data_as(pointer), ct.byref(error)
        )
        assert error.value == 0 and np.isfinite(actual)
        np.testing.assert_allclose(actual, old, atol=2e-12, rtol=2e-12)
        old_energy += old
        alias_energy += actual
        if len(set(sources)) < 6:
            emitted_probe.energy(
                False, *arguments, poisoned.ctypes.data_as(pointer), ct.byref(error)
            )
            assert error.value != 0
    np.testing.assert_allclose(
        [old_energy, alias_energy], reference(inputs, ovvv), atol=3e-12, rtol=3e-12
    )


def test_all_equal_tile_still_checks_nonfinite_moments(emitted_probe: Any) -> None:
    inputs, _ = case(1, 3, 4)
    pointer = ct.POINTER(ct.c_double)
    input_pointers = (pointer * 9)(*(array.ctypes.data_as(pointer) for array in inputs))
    moments = np.full((6, 3, 3, 3), np.nan)
    error = ct.c_int()
    emitted_probe.energy(
        True,
        1,
        3,
        0,
        0,
        0,
        6,
        input_pointers,
        moments.ctypes.data_as(pointer),
        ct.byref(error),
    )
    assert error.value != 0


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DF_TRIPLES_HISTORICAL_SOURCE_AUDIT") != "1",
    reason="opt-in historical byte audit; executable numerical contracts run normally",
)
def test_legacy_math_sources_and_paired_execution_header_are_pinned() -> None:
    """Pin unchanged math separately from the reviewed prepared-pair binding."""
    source = cuda_source()
    original = source[
        source.index("__global__ void tile_kernel") : source.index(
            "__global__ void distinct_tile_kernel"
        )
    ]
    assert (
        hashlib.sha256(original.encode()).hexdigest()
        == "ec1e4552be2b2f9165dc7109843990b3fd217fafc3699f53bc7cec379457d77e"
    )
    generated_header = header()
    start = generated_header.index("/** Alias only equal physical occupied tuples;")
    end = generated_header.index("struct Inputs", start)
    legacy_header = generated_header[:start] + generated_header[end:]
    binding = native_execution_header()
    assert legacy_header.count(binding) == 1
    mathematical_header = legacy_header.replace(binding, "", 1)
    # This hash is identical to the pre-pairing master header with only its
    # native execution binding removed; no mathematical source is normalized.
    assert (
        hashlib.sha256(mathematical_header.encode()).hexdigest()
        == "3f6542d55ea65f13db2b993b1c7d9f40572b866f82ec966541094002d059b355"
    )
    # Also pin the complete current header, including the intentionally added
    # prepared-pair binding and its execution identity.
    assert (
        hashlib.sha256(legacy_header.encode()).hexdigest()
        == "9872d3a585415f6b76b4e8d6aae36bfb3346a7e84c262a54407cbcccf0b3a98d"
    )
    # Reviewed against the pre-open-shell emitter: only split dimension
    # declarations and guards against empty CUDA launches differ. The scalar
    # reduction still runs for an empty input; test_emitted_gap_response covers
    # that contract and nonfinite rejection without pinning source spelling.
    assert (
        hashlib.sha256(response_cuda_source().encode()).hexdigest()
        == "3b4cd8ccd64a46929e239d14e9033355314fc91b1badad7399118aa1f2541565"
    )
    assert (
        hashlib.sha256(fock_cuda_source().encode()).hexdigest()
        == "f78824786a1eaabdb7a4880fe7a30581a763e81941c900f60dca3e3674efdd18"
    )


def test_forces_keep_full_response_materialization() -> None:
    """Forward-only copies never remap independent response cotangent slots."""
    owner = (ROOT / "src/cc/df_triples_cuda.cu").read_text()
    joint_start = owner.index("DFCudaCombinedResponseResult pullback_and_fock_df_cuda(")
    response = owner[
        owner.index("static DFCudaResponseResult pullback_df_cuda_impl") : joint_start
    ]
    assert "MomentSourceMap" not in response and "energy_distinct_tile" not in response
    joint = owner[joint_start:]
    reverse = joint[
        joint.index("const auto run_pullback") : joint.index(
            "const bool distinct_moments"
        )
    ]
    assert "sources" not in reverse and "MomentSourceMap" not in reverse
    assert "bar_w + perm * p.v3" in reverse
    assert "d.w_contraction_storage_bits == 64" in joint
    assert "d.w_contraction_compute_bits == 64" in joint
    assert "d.w_contraction_accumulation_bits == 64" in joint
    assert "cudaMemcpyDeviceToDevice" in joint
    assert "energy_distinct_tile" not in joint
    endpoint = (ROOT / "src/methods/df_ccsdt_force.cu").read_text()
    assert (
        "if (forces) {\n      auto response = cc::triples::pullback_and_fock_df_cuda("
        in endpoint
    )
    assert "} else {\n      result.triples = cc::triples::evaluate_df_cuda(" in endpoint


@pytest.mark.parametrize(
    "available,expected",
    [
        (("c++", "sccache", "ccache"), "sccache"),
        (("c++", "sccache"), "sccache"),
        (("c++", "ccache"), "ccache"),
        (("c++",), None),
        (("sccache", "ccache"), None),
        ((), None),
    ],
)
def test_emitted_probe_selects_supported_cache_before_generation(
    available: tuple[str, ...],
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    commands = []

    def run(command: list[str], **kwargs: Any) -> None:
        commands.append(command)
        assert command == [f"/tools/{expected}", "--version"]
        assert kwargs == {"check": True, "capture_output": True}

    class GenerationReached(Exception):
        pass

    def generate() -> str:
        raise GenerationReached

    monkeypatch.setattr(
        shutil, "which", lambda name: f"/tools/{name}" if name in available else None
    )
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setitem(globals(), "cuda_source", generate)
    if expected is None:
        with pytest.raises(pytest.skip.Exception, match="sccache or ccache required"):
            emitted_probe.__wrapped__(tmp_path_factory)
        assert not commands
    else:
        with pytest.raises(GenerationReached):
            emitted_probe.__wrapped__(tmp_path_factory)
        assert commands == [[f"/tools/{expected}", "--version"]]


@pytest.mark.parametrize("virtuals", [0, 1, 3, 5])
def test_emitted_gap_response(emitted_probe: Any, virtuals: int) -> None:
    """Preserve all cotangents and execute empty scalar reductions, not zero grids."""
    values = np.random.default_rng(2944).normal(size=(virtuals,) * 3)
    output = np.full(3 + virtuals, np.nan)
    pointer = ct.POINTER(ct.c_double)
    error = ct.c_int()
    status = emitted_probe.gap_response(
        virtuals,
        values.ctypes.data_as(pointer),
        output.ctypes.data_as(pointer),
        ct.byref(error),
    )
    assert status == 0 and error.value == 0
    expected = np.concatenate(
        (
            np.repeat(values.sum(), 3),
            -(
                values.sum(axis=(0, 1))
                + values.sum(axis=(0, 2))
                + values.sum(axis=(1, 2))
            ),
        )
    )
    np.testing.assert_allclose(output, expected, atol=1e-12, rtol=1e-12)
    if virtuals:
        values.flat[0] = np.nan
        error.value = 0
        emitted_probe.gap_response(
            virtuals,
            values.ctypes.data_as(pointer),
            output.ctypes.data_as(pointer),
            ct.byref(error),
        )
        assert error.value != 0
