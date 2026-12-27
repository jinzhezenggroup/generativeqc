"""Compiled ordered host contractions, fallbacks and transactional admission."""

from __future__ import annotations

import ctypes as ct
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
)
from generativeqc_compiler.tensor.host_affine import emit_affine_host

ROOT = Path(__file__).resolve().parents[2]
POINTER = ct.POINTER(ct.c_double)
EXTENTS = {"row": "rows", "column": "columns", "reduction": "reductions"}


class Array(ct.Structure):
    """Borrow an explicitly sized, contiguous FP64 buffer."""

    _fields_ = [("data", POINTER), ("elements", ct.c_size_t)]


def _programs() -> dict[str, Program]:
    spaces = {
        label: IndexSpace(name, "auxiliary", 3)
        for label, name in (("i", "row"), ("j", "column"), ("k", "reduction"))
    }

    def tensor(name: str, labels: str) -> Any:
        return input_tensor(
            name,
            TensorSpec(
                tuple(
                    Index(f"axis_{axis}", spaces[label])
                    for axis, label in enumerate(labels)
                ),
                role="input",
            ),
        )

    programs = {}
    for ordinal, equation in enumerate(
        ("ik,kj->ij", "ki,kj->ij", "ik,jk->ij", "ki,jk->ij", "ik,kj->ji")
    ):
        for suffix, coefficient in (
            ("unit", 1),
            ("fraction", Fraction(1, 3)),
            ("large", 1 << 40),
        ):
            left, right = equation.split("->")[0].split(",")
            programs[f"layout_{ordinal}_{suffix}"] = Program(
                {
                    "out": einsum(
                        equation,
                        tensor("left", left),
                        tensor("right", right),
                        coefficient=coefficient,
                    )
                }
            )
    programs["diagonal"] = Program(
        {"out": einsum("kk,ij->ij", tensor("left", "kk"), tensor("right", "ij"))}
    )
    programs["ternary"] = Program(
        {
            "out": einsum(
                "ik,kj,ij->ij",
                tensor("left", "ik"),
                tensor("right", "kj"),
                tensor("third", "ij"),
            )
        }
    )
    return programs


@pytest.fixture(scope="module", params=[False, True], ids=["native", "scalar-fallback"])
def native(tmp_path_factory: Any, required_native_cxx: Any, request: Any) -> Any:
    """Compile the same graph with serial and ordered execution schedules."""
    directory = tmp_path_factory.mktemp("host-affine-ordered")
    programs = _programs()
    sources = [ROOT / "tests/native/ordered_binary_contraction_probe.cpp"]
    for variant in ("serial", "ordered"):
        (directory / f"{variant}.hpp").write_text(
            emit_affine_host(
                programs,
                namespace=variant,
                extents=EXTENTS,
                ordered_binary_contractions=variant == "ordered",
            )
        )
        source = directory / f"{variant}.cpp"
        source.write_text(f'''
#include "{variant}.hpp"
namespace maps = {variant};
extern "C" int {variant}_query(const char* name, std::size_t rows, std::size_t columns,
                              std::size_t reductions, std::size_t* bytes, std::size_t* work) {{
  maps::Extents shape{{}}; shape.rows = rows; shape.columns = columns; shape.reductions = reductions;
  for (const auto& program : maps::programs()) if (program.name == name)
    return program.workspace(shape, *bytes) && program.work(shape, *work) ? 0 : -1;
  return -1;
}}
extern "C" int {variant}_apply(const char* name, std::size_t rows, std::size_t columns,
    std::size_t reductions, const maps::Input* inputs, std::size_t input_count,
    const maps::Output* outputs, std::size_t output_count, double* arena, std::size_t arena_count) {{
  maps::Extents shape{{}}; shape.rows = rows; shape.columns = columns; shape.reductions = reductions;
  for (const auto& program : maps::programs()) if (program.name == name)
    return static_cast<int>(program.evaluate(shape, {{inputs, input_count}}, {{outputs, output_count}},
                                            {{arena, arena_count}}));
  return -1;
}}
''')
        sources.append(source)
    library = required_native_cxx.build_shared(
        sources,
        directory / "ordered.so",
        compile_args=[
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-I" + str(ROOT / "src"),
            *(["-DGQC_ORDERED_BINARY_FORCE_SCALAR=1"] if request.param else []),
        ],
    )
    loaded = ct.CDLL(str(library))
    for variant in ("serial", "ordered"):
        getattr(loaded, variant + "_query").argtypes = (
            [ct.c_char_p] + [ct.c_size_t] * 3 + [ct.POINTER(ct.c_size_t)] * 2
        )
        getattr(loaded, variant + "_apply").argtypes = (
            [ct.c_char_p]
            + [ct.c_size_t] * 3
            + [ct.POINTER(Array), ct.c_size_t] * 2
            + [POINTER, ct.c_size_t]
        )
    return loaded, programs


def _call(
    native: Any,
    variant: str,
    name: str,
    shape: tuple[int, int, int],
    pattern: str = "random",
    failure: str = "",
) -> tuple[int, np.ndarray, int, int]:
    loaded, programs = native
    program = programs[name]
    extents = dict(zip(EXTENTS, shape, strict=True))
    rng = np.random.default_rng(28442848)
    arrays = []
    for node in sorted(
        (node for node in program.nodes if node.op == "input"),
        key=lambda node: node.attrs["name"],
    ):
        dimensions = tuple(extents[axis.space.name] for axis in node.spec.indices)
        values = rng.normal(size=dimensions)
        if pattern == "range":
            values = np.ldexp(values, rng.integers(-450, 451, size=dimensions))
        elif pattern == "coefficient_overflow":
            values.fill(
                float.fromhex("0x1p1000")
                if node.attrs["name"] == "left"
                else float.fromhex("0x1p-1000")
            )
        elif pattern == "unit_overflow":
            values.fill(1e200)
        elif pattern == "zeros":
            values = np.resize(
                np.array([0.0, -0.0, np.nextafter(0.0, 1.0), -np.nextafter(0.0, 1.0)]),
                dimensions,
            )
        arrays.append(np.ascontiguousarray(values))
    node = program.outputs["out"]
    output = np.full(
        tuple(extents[axis.space.name] for axis in node.spec.indices), -781.25
    )
    bytes_, work = ct.c_size_t(), ct.c_size_t()
    assert (
        getattr(loaded, variant + "_query")(
            name.encode(), *shape, ct.byref(bytes_), ct.byref(work)
        )
        == 0
    )
    arena = np.empty(bytes_.value // 8)
    inputs = (Array * len(arrays))(
        *(Array(values.ctypes.data_as(POINTER), values.size) for values in arrays)
    )
    outputs = (Array * 1)(Array(output.ctypes.data_as(POINTER), output.size))
    arena_count = arena.size
    if failure == "short_arena":
        arena_count -= 1
    elif failure == "input_output_alias":
        outputs[0].data = inputs[0].data
    elif failure == "input_arena_alias":
        inputs[0].data = arena.ctypes.data_as(POINTER)
    elif failure == "output_arena_alias":
        outputs[0].data = arena.ctypes.data_as(POINTER)
    elif failure == "misaligned_output":
        outputs[0].data = ct.cast(ct.c_void_p(output.ctypes.data + 1), POINTER)
    elif failure == "null_input":
        inputs[0].data = POINTER()
    elif failure == "wrong_size":
        outputs[0].elements += 1
    elif failure == "nonfinite_input":
        arrays[0].flat[0] = np.nan
    snapshots = [array.copy() for array in arrays]
    status = getattr(loaded, variant + "_apply")(
        name.encode(),
        *shape,
        inputs,
        len(inputs),
        outputs,
        len(outputs),
        arena.ctypes.data_as(POINTER),
        arena_count,
    )
    for values, expected in zip(arrays, snapshots, strict=True):
        np.testing.assert_array_equal(values.view(np.uint64), expected.view(np.uint64))
    return status, output, bytes_.value, work.value


@pytest.mark.parametrize(
    "shape",
    [
        (0, 0, 0),
        (0, 5, 7),
        (4, 0, 7),
        (4, 9, 0),
        (5, 4, 0),
        (7, 9, 0),
        (1, 1, 1),
        (3, 7, 17),
        (4, 4, 5),
        (5, 5, 9),
        (8, 8, 17),
        (9, 9, 23),
        (17, 19, 23),
    ],
)
@pytest.mark.parametrize(
    "pattern", ["random", "range", "zeros", "coefficient_overflow", "unit_overflow"]
)
def test_ordered_contractions_preserve_rounding_and_nonunit_fallback(
    native: Any, shape: tuple[int, int, int], pattern: str
) -> None:
    for name in native[1]:
        serial, expected, bytes_, work = _call(native, "serial", name, shape, pattern)
        ordered, actual, scheduled_bytes, scheduled_work = _call(
            native, "ordered", name, shape, pattern
        )
        assert (serial, bytes_, work) == (ordered, scheduled_bytes, scheduled_work)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        if serial:
            np.testing.assert_array_equal(actual, -781.25)


@pytest.mark.parametrize(
    "failure",
    [
        "short_arena",
        "input_output_alias",
        "input_arena_alias",
        "output_arena_alias",
        "misaligned_output",
        "null_input",
        "wrong_size",
        "nonfinite_input",
    ],
)
def test_ordered_contractions_keep_transactional_binding_guards(
    native: Any, failure: str
) -> None:
    for variant in ("serial", "ordered"):
        status, output, _, _ = _call(
            native, variant, "layout_0_unit", (3, 7, 17), failure=failure
        )
        assert status == (
            2 if failure == "short_arena" else 3 if failure == "nonfinite_input" else 1
        )
        np.testing.assert_array_equal(output, -781.25)


def test_ordered_contractions_reject_overflow_before_allocation(native: Any) -> None:
    loaded, _ = native
    for variant in ("serial", "ordered"):
        bytes_, work = ct.c_size_t(), ct.c_size_t()
        assert (
            getattr(loaded, variant + "_query")(
                b"layout_0_unit",
                (1 << (8 * ct.sizeof(ct.c_size_t))) - 1,
                7,
                17,
                ct.byref(bytes_),
                ct.byref(work),
            )
            != 0
        )


def test_ordered_native_strides_tails_and_empty_shapes(native: Any) -> None:
    assert native[0].ordered_binary_qualification() > 0


@pytest.mark.parametrize("policy", [None, 0, 1, "ordered"])
def test_ordered_schedule_requires_an_explicit_boolean(policy: object) -> None:
    with pytest.raises(TypeError, match="ordered_binary_contractions"):
        emit_affine_host(
            _programs(),
            namespace="test",
            extents=EXTENTS,
            ordered_binary_contractions=policy,
        )


def test_batched_scaled_and_multi_axis_host_contractions_preserve_exact_bits(
    tmp_path: Path, required_native_cxx: Any
) -> None:
    """Batched multi-axis, multi-scalar, and OpenMP contractions preserve exact uint64 bits."""
    from generativeqc_compiler.tensor import reduce_sum

    b = IndexSpace("batch", "batch", 2)
    m = IndexSpace("row", "orbital", 3)
    n = IndexSpace("col", "orbital", 3)
    k = IndexSpace("red", "auxiliary", 3)
    l_sp = IndexSpace("red2", "auxiliary", 2)
    p = IndexSpace("pt", "batch", 3)

    def idx(name: str, space: IndexSpace) -> Index:
        return Index(name, space)

    lhs_b = input_tensor(
        "lhs", TensorSpec((idx("b", b), idx("i", m), idx("k", k)), role="input")
    )
    rhs_b = input_tensor(
        "rhs", TensorSpec((idx("b", b), idx("k", k), idx("j", n)), role="input")
    )
    lhs_2k = input_tensor(
        "lhs2",
        TensorSpec(
            (idx("b", b), idx("i", m), idx("k", k), idx("l", l_sp)), role="input"
        ),
    )
    rhs_2k = input_tensor(
        "rhs2",
        TensorSpec(
            (idx("b", b), idx("k", k), idx("l", l_sp), idx("j", n)), role="input"
        ),
    )
    phi = input_tensor("phi", TensorSpec((idx("p", p), idx("i", m)), role="input"))
    dens = input_tensor("dens", TensorSpec((idx("i", m), idx("j", m)), role="input"))
    vec_a = input_tensor("va", TensorSpec((idx("i", m),), role="input"))
    vec_b = input_tensor("vb", TensorSpec((idx("i", m),), role="input"))
    progs = {
        "batched_scaled": Program(
            {"out": einsum("bik,bkj->bij", lhs_b, rhs_b, coefficient=Fraction(-2, 3))}
        ),
        "batched_multi_k": Program({"out": einsum("bikl,bklj->bij", lhs_2k, rhs_2k)}),
        "bilinear": Program({"out": einsum("pi,ij,pj->p", phi, dens, phi)}),
        "multi_scalar": Program(
            {
                "dot": einsum("i,i->", vec_a, vec_b),
                "total": reduce_sum(vec_a, (0,)),
            }
        ),
    }
    ext = {
        "batch": "nb",
        "row": "nm",
        "col": "nn",
        "red": "nk",
        "red2": "nl",
        "pt": "np",
    }
    sources = []
    for variant, ordered in (("standalone", False), ("ordered", True)):
        (tmp_path / f"{variant}.hpp").write_text(
            emit_affine_host(
                progs,
                namespace=variant,
                extents=ext,
                ordered_binary_contractions=ordered,
            )
        )
        src = tmp_path / f"{variant}.cpp"
        src.write_text(f'''
#include <vector>
#include "{variant}.hpp"
namespace ns = {variant};
extern "C" int {variant}_batched(std::size_t nb, std::size_t nm, std::size_t nn, std::size_t nk,
    const double* lhs, const double* rhs, double* out) {{
  const ns::Extents shape{{nb, nk, 0, nm, nn, 0}};
  std::size_t bytes = 0;
  if (!ns::workspace_batched_scaled(shape, bytes)) return -1;
  std::vector<double> arena(bytes / 8 + 1);
  ns::Input ins[2] = {{{{lhs, nb * nm * nk}}, {{rhs, nb * nk * nn}}}};
  ns::Output outs[1] = {{{{out, nb * nm * nn}}}};
  return static_cast<int>(ns::evaluate_batched_scaled(shape, ins, outs, arena));
}}
extern "C" int {variant}_batched2k(std::size_t nb, std::size_t nm, std::size_t nn, std::size_t nk,
    std::size_t nl, const double* lhs, const double* rhs, double* out) {{
  const ns::Extents shape{{nb, nk, nl, nm, nn, 0}};
  std::size_t bytes = 0;
  if (!ns::workspace_batched_multi_k(shape, bytes)) return -1;
  std::vector<double> arena(bytes / 8 + 1);
  ns::Input ins[2] = {{{{lhs, nb * nm * nk * nl}}, {{rhs, nb * nk * nl * nn}}}};
  ns::Output outs[1] = {{{{out, nb * nm * nn}}}};
  return static_cast<int>(ns::evaluate_batched_multi_k(shape, ins, outs, arena));
}}
extern "C" int {variant}_bilinear(std::size_t np, std::size_t nm,
    const double* dens, const double* phi, double* out) {{
  const ns::Extents shape{{0, 0, 0, nm, 0, np}};
  std::size_t bytes = 0;
  if (!ns::workspace_bilinear(shape, bytes)) return -1;
  std::vector<double> arena(bytes / 8 + 1);
  ns::Input ins[2] = {{{{dens, nm * nm}}, {{phi, np * nm}}}};
  ns::Output outs[1] = {{{{out, np}}}};
  return static_cast<int>(ns::evaluate_bilinear(shape, ins, outs, arena));
}}
extern "C" int {variant}_scalars(std::size_t nm, const double* va, const double* vb,
    double* dot_out, double* sum_out) {{
  const ns::Extents shape{{0, 0, 0, nm, 0, 0}};
  std::size_t bytes = 0;
  if (!ns::workspace_multi_scalar(shape, bytes)) return -1;
  std::vector<double> arena(bytes / 8 + 1);
  ns::Input ins[2] = {{{{va, nm}}, {{vb, nm}}}};
  ns::Output outs[2] = {{{{dot_out, 1}}, {{sum_out, 1}}}};
  return static_cast<int>(ns::evaluate_multi_scalar(shape, ins, outs, arena));
}}
''')
        sources.append(src)

    base_args = [
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-I" + str(ROOT / "src"),
    ]
    import contextlib
    import subprocess

    lib_1t_path = required_native_cxx.build_shared(
        sources, tmp_path / "batched_1t.so", compile_args=base_args
    )
    libs = [ct.CDLL(str(lib_1t_path))]
    with contextlib.suppress(subprocess.CalledProcessError, OSError):
        lib_omp_path = required_native_cxx.build_shared(
            sources,
            tmp_path / "batched_omp.so",
            compile_args=[*base_args, "-fopenmp"],
            link_args=["-fopenmp"],
        )
        libs.append(ct.CDLL(str(lib_omp_path)))

    for lib in libs:
        for variant in ("standalone", "ordered"):
            getattr(lib, f"{variant}_batched").argtypes = [
                ct.c_size_t,
                ct.c_size_t,
                ct.c_size_t,
                ct.c_size_t,
                POINTER,
                POINTER,
                POINTER,
            ]
            getattr(lib, f"{variant}_batched2k").argtypes = [
                ct.c_size_t,
                ct.c_size_t,
                ct.c_size_t,
                ct.c_size_t,
                ct.c_size_t,
                POINTER,
                POINTER,
                POINTER,
            ]
            getattr(lib, f"{variant}_bilinear").argtypes = [
                ct.c_size_t,
                ct.c_size_t,
                POINTER,
                POINTER,
                POINTER,
            ]
            getattr(lib, f"{variant}_scalars").argtypes = [
                ct.c_size_t,
                POINTER,
                POINTER,
                POINTER,
                POINTER,
            ]

    rng = np.random.default_rng(99)
    # 1. Batched scaled contraction (including empty and OpenMP-threshold shapes).
    for nb, nm, nn, nk in ((0, 5, 7, 3), (3, 5, 9, 0), (2, 17, 19, 130)):
        lhs = np.ascontiguousarray(rng.normal(size=(nb, nm, nk)))
        rhs = np.ascontiguousarray(rng.normal(size=(nb, nk, nn)))
        lp = lhs.ctypes.data_as(POINTER) if lhs.size else POINTER()
        rp = rhs.ctypes.data_as(POINTER) if rhs.size else POINTER()
        ref = None
        for lib in libs:
            for variant in ("standalone", "ordered"):
                out = np.full((nb, nm, nn), -1.0)
                op = out.ctypes.data_as(POINTER) if out.size else POINTER()
                assert (
                    getattr(lib, f"{variant}_batched")(nb, nm, nn, nk, lp, rp, op) == 0
                )
                if ref is None:
                    ref = out.copy()
                else:
                    np.testing.assert_array_equal(
                        out.view(np.uint64), ref.view(np.uint64)
                    )
        expected = np.einsum("bik,bkj->bij", (-2.0 / 3.0) * lhs, rhs)
        assert ref is not None
        np.testing.assert_allclose(ref, expected, atol=1e-12, rtol=1e-12)

    # 2. Multi-axis reduced batched contraction (bikl,bklj->bij; verifies != 0 bool check).
    for nb, nm, nn, nk, nl in ((2, 5, 7, 0, 3), (2, 5, 7, 3, 0), (2, 9, 11, 4, 3)):
        lhs = np.ascontiguousarray(rng.normal(size=(nb, nm, nk, nl)))
        rhs = np.ascontiguousarray(rng.normal(size=(nb, nk, nl, nn)))
        lp = lhs.ctypes.data_as(POINTER) if lhs.size else POINTER()
        rp = rhs.ctypes.data_as(POINTER) if rhs.size else POINTER()
        ref = None
        for lib in libs:
            for variant in ("standalone", "ordered"):
                out = np.full((nb, nm, nn), -1.0)
                op = out.ctypes.data_as(POINTER) if out.size else POINTER()
                assert (
                    getattr(lib, f"{variant}_batched2k")(nb, nm, nn, nk, nl, lp, rp, op)
                    == 0
                )
                if ref is None:
                    ref = out.copy()
                else:
                    np.testing.assert_array_equal(
                        out.view(np.uint64), ref.view(np.uint64)
                    )
        expected = np.einsum("bikl,bklj->bij", lhs, rhs)
        assert ref is not None
        np.testing.assert_allclose(ref, expected, atol=1e-12, rtol=1e-12)

    # 3. Multi-axis hoisted bilinear contraction (including OpenMP-threshold points >= 256).
    for np_, nm in ((0, 5), (7, 0), (260, 9)):
        dens = np.ascontiguousarray(rng.normal(size=(nm, nm)))
        phi_a = np.ascontiguousarray(rng.normal(size=(np_, nm)))
        dp = dens.ctypes.data_as(POINTER) if dens.size else POINTER()
        pp = phi_a.ctypes.data_as(POINTER) if phi_a.size else POINTER()
        ref = None
        for lib in libs:
            for variant in ("standalone", "ordered"):
                out = np.full(np_, -1.0)
                op = out.ctypes.data_as(POINTER) if out.size else POINTER()
                assert getattr(lib, f"{variant}_bilinear")(np_, nm, dp, pp, op) == 0
                if ref is None:
                    ref = out.copy()
                else:
                    np.testing.assert_array_equal(
                        out.view(np.uint64), ref.view(np.uint64)
                    )
        expected = np.einsum("pi,ij,pj->p", phi_a, dens, phi_a)
        assert ref is not None
        np.testing.assert_allclose(ref, expected, atol=1e-12, rtol=1e-12)

    # 4. Multiple rank-0 scalar reductions in one program (regression for `double sum` scoping).
    for nm in (0, 11):
        va = np.ascontiguousarray(rng.normal(size=(nm,)))
        vb = np.ascontiguousarray(rng.normal(size=(nm,)))
        vap = va.ctypes.data_as(POINTER) if va.size else POINTER()
        vbp = vb.ctypes.data_as(POINTER) if vb.size else POINTER()
        ref_dot = ref_sum = None
        for lib in libs:
            for variant in ("standalone", "ordered"):
                dot_o = np.full(1, -1.0)
                sum_o = np.full(1, -1.0)
                assert (
                    getattr(lib, f"{variant}_scalars")(
                        nm,
                        vap,
                        vbp,
                        dot_o.ctypes.data_as(POINTER),
                        sum_o.ctypes.data_as(POINTER),
                    )
                    == 0
                )
                if ref_dot is None or ref_sum is None:
                    ref_dot, ref_sum = dot_o.copy(), sum_o.copy()
                else:
                    np.testing.assert_array_equal(
                        dot_o.view(np.uint64), ref_dot.view(np.uint64)
                    )
                    np.testing.assert_array_equal(
                        sum_o.view(np.uint64), ref_sum.view(np.uint64)
                    )
        assert ref_dot is not None and ref_sum is not None
        np.testing.assert_allclose(ref_dot[0], float(np.dot(va, vb)), atol=1e-12)
        np.testing.assert_allclose(ref_sum[0], float(np.sum(va)), atol=1e-12)


@pytest.mark.parametrize("with_openmp", [False, True])
def test_host_affine_fused_elementwise_tiled_transpose_broadcast_and_reduce_parity(
    tmp_path: Path, required_native_cxx: Any, with_openmp: bool
) -> None:
    """Verify optimized host_affine elementwise, tiled/coalesced transpose,
    broadcast, and vectorized reduce kernels under strict C++20 warnings."""
    from generativeqc_compiler.tensor import (
        broadcast,
        transpose,
    )
    from generativeqc_compiler.tensor.affine_passes import AffineSchedulePolicy
    from generativeqc_compiler.tensor.ir import constant

    o_sp = IndexSpace("o", "occupied", 2)
    v_sp = IndexSpace("v", "virtual", 3)
    b_sp = IndexSpace("b", "batch", 2)
    o0, o1 = Index("o0", o_sp), Index("o1", o_sp)
    v0, v1 = Index("v0", v_sp), Index("v1", v_sp)
    b0 = Index("b0", b_sp)

    sc = input_tensor("sc", TensorSpec((), role="input"))
    vec_v = input_tensor("vec_v", TensorSpec((v0,), role="input"))
    vec_o = input_tensor("vec_o", TensorSpec((o0,), role="input"))
    mat_ov = input_tensor("mat_ov", TensorSpec((o0, v0), role="input"))
    mat_ov2 = input_tensor("mat_ov2", TensorSpec((o0, v0), role="input"))
    t3 = input_tensor("t3", TensorSpec((b0, o0, v0), role="input"))
    t4 = input_tensor("t4", TensorSpec((o0, o1, v0, v1), role="input"))
    k2 = constant((2,) * 6, TensorSpec((o0, v0), role="constant"))

    fused_ew = add(multiply(add(mat_ov, mat_ov2, coefficients=(2, -1)), k2), mat_ov)
    progs = {
        "fused_ew": Program({"out": fused_ew}),
        "tr_2d": Program({"out": transpose(mat_ov, (1, 0))}),
        "tr_3d": Program({"out": transpose(t3, (0, 2, 1))}),
        "tr_4d_inner": Program({"out": transpose(t4, (1, 0, 2, 3))}),
        "tr_4d_gen": Program({"out": transpose(t4, (2, 0, 3, 1))}),
        "bc_scalar": Program({"out": broadcast(sc, (o0, v0), ())}),
        "bc_trail": Program({"out": broadcast(vec_v, (o0, v0), (1,))}),
        "bc_lead": Program({"out": broadcast(vec_o, (o0, v0), (0,))}),
        "bc_gen": Program({"out": broadcast(vec_o, (b0, o0, v0), (1,))}),
        "red_full": Program({"out": reduce_sum(mat_ov, (0, 1))}),
        "red_trail": Program({"out": reduce_sum(mat_ov, (1,))}),
        "red_lead": Program({"out": reduce_sum(t3, (0,))}),
        "red_mid": Program({"out": reduce_sum(t3, (1,))}),
    }
    ext = {"o": "no", "v": "nv", "b": "nb"}
    hdr = tmp_path / "aff_ops.hpp"
    hdr.write_text(
        emit_affine_host(
            progs,
            namespace="aff_ops",
            extents=ext,
            schedule=AffineSchedulePolicy(fuse_elementwise=True),
        ),
        encoding="utf-8",
    )
    drv = tmp_path / f"aff_drv_{int(with_openmp)}.cpp"
    drv.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>
#include "aff_ops.hpp"

using namespace aff_ops;

template <class EvalFn, class WsFn>
static Status run_prog(Extents sh, WsFn ws_fn, EvalFn ev_fn,
                       std::vector<Input> ins, std::vector<Output> outs) {
  std::size_t bytes = 0;
  if (!ws_fn(sh, bytes)) return Status::invalid_binding;
  std::vector<double> arena(bytes / sizeof(double) + 1, 0.0);
  return ev_fn(sh, ins, outs, arena);
}

int main() {
  // Non-tile-multiple extents with no*nv = 17*19 = 323 > 256 (tests kColTile=256 + tail).
  const std::size_t nb = 4, no = 17, nv = 19;
  const Extents sh{nb, no, nv};
  auto make = [](std::size_t n, double a, double b) {
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = a * std::sin(double(i + 1) * 0.37) + b;
    return v;
  };
  const double sc_v = 2.75;
  auto vec_v = make(nv, 1.1, -0.2);
  auto vec_o = make(no, -0.9, 0.4);
  auto m1 = make(no * nv, 1.3, 0.1);
  auto m2 = make(no * nv, -0.7, 0.5);
  auto t3 = make(nb * no * nv, 0.8, -0.3);
  auto t4 = make(no * no * nv * nv, 0.4, 0.05);

  auto close = [](double a, double b) {
    return std::abs(a - b) <= 1e-12 * std::fmax(1.0, std::abs(b));
  };

  // 1. Fused elementwise + NaN rejection
  {
    std::vector<double> out(no * nv);
    assert(run_prog(sh, workspace_fused_ew, evaluate_fused_ew,
                    {{m1.data(), m1.size()}, {m2.data(), m2.size()}},
                    {{out.data(), out.size()}}) == Status::success);
    for (std::size_t i = 0; i < no * nv; ++i)
      assert(close(out[i], (2.0 * m1[i] - m2[i]) * 2.0 + m1[i]));
    auto m1_nan = m1;
    m1_nan[5] = std::numeric_limits<double>::quiet_NaN();
    assert(run_prog(sh, workspace_fused_ew, evaluate_fused_ew,
                    {{m1_nan.data(), m1_nan.size()}, {m2.data(), m2.size()}},
                    {{out.data(), out.size()}}) == Status::nonfinite);
  }
  // 2. Transposes: 2D, 3D batched, 4D inner-slab, 4D general
  {
    std::vector<double> o2(nv * no);
    assert(run_prog(sh, workspace_tr_2d, evaluate_tr_2d,
                    {{m1.data(), m1.size()}}, {{o2.data(), o2.size()}}) == Status::success);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < nv; ++j) assert(o2[j * no + i] == m1[i * nv + j]);

    std::vector<double> o3(nb * nv * no);
    assert(run_prog(sh, workspace_tr_3d, evaluate_tr_3d,
                    {{t3.data(), t3.size()}}, {{o3.data(), o3.size()}}) == Status::success);
    for (std::size_t b = 0; b < nb; ++b)
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t j = 0; j < nv; ++j)
          assert(o3[(b * nv + j) * no + i] == t3[(b * no + i) * nv + j]);

    std::vector<double> o4i(no * no * nv * nv), o4g(no * no * nv * nv);
    assert(run_prog(sh, workspace_tr_4d_inner, evaluate_tr_4d_inner,
                    {{t4.data(), t4.size()}}, {{o4i.data(), o4i.size()}}) == Status::success);
    assert(run_prog(sh, workspace_tr_4d_gen, evaluate_tr_4d_gen,
                    {{t4.data(), t4.size()}}, {{o4g.data(), o4g.size()}}) == Status::success);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < no; ++j)
        for (std::size_t a = 0; a < nv; ++a)
          for (std::size_t b = 0; b < nv; ++b) {
            const double v = t4[((i * no + j) * nv + a) * nv + b];
            assert(o4i[((j * no + i) * nv + a) * nv + b] == v);
            assert(o4g[((a * no + i) * nv + b) * no + j] == v);
          }
  }
  // 3. Broadcasts: scalar, trailing, leading, general
  {
    std::vector<double> bs(no * nv), bt(no * nv), bl(no * nv), bg(nb * no * nv);
    assert(run_prog(sh, workspace_bc_scalar, evaluate_bc_scalar,
                    {{&sc_v, 1}}, {{bs.data(), bs.size()}}) == Status::success);
    assert(run_prog(sh, workspace_bc_trail, evaluate_bc_trail,
                    {{vec_v.data(), vec_v.size()}}, {{bt.data(), bt.size()}}) == Status::success);
    assert(run_prog(sh, workspace_bc_lead, evaluate_bc_lead,
                    {{vec_o.data(), vec_o.size()}}, {{bl.data(), bl.size()}}) == Status::success);
    assert(run_prog(sh, workspace_bc_gen, evaluate_bc_gen,
                    {{vec_o.data(), vec_o.size()}}, {{bg.data(), bg.size()}}) == Status::success);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < nv; ++j) {
        assert(bs[i * nv + j] == sc_v);
        assert(bt[i * nv + j] == vec_v[j]);
        assert(bl[i * nv + j] == vec_o[i]);
      }
    for (std::size_t b = 0; b < nb; ++b)
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t j = 0; j < nv; ++j)
          assert(bg[(b * no + i) * nv + j] == vec_o[i]);
  }
  // 4. Reductions: full, trailing, leading (>256 cols), middle + empty extent
  {
    double rf = -1.0;
    std::vector<double> rt(no), rl(no * nv), rm(nb * nv);
    assert(run_prog(sh, workspace_red_full, evaluate_red_full,
                    {{m1.data(), m1.size()}}, {{&rf, 1}}) == Status::success);
    assert(run_prog(sh, workspace_red_trail, evaluate_red_trail,
                    {{m1.data(), m1.size()}}, {{rt.data(), rt.size()}}) == Status::success);
    assert(run_prog(sh, workspace_red_lead, evaluate_red_lead,
                    {{t3.data(), t3.size()}}, {{rl.data(), rl.size()}}) == Status::success);
    assert(run_prog(sh, workspace_red_mid, evaluate_red_mid,
                    {{t3.data(), t3.size()}}, {{rm.data(), rm.size()}}) == Status::success);
    double ref_full = 0.0;
    for (std::size_t i = 0; i < no; ++i) {
      double rs = 0.0;
      for (std::size_t j = 0; j < nv; ++j) {
        rs += m1[i * nv + j];
        ref_full += m1[i * nv + j];
      }
      assert(close(rt[i], rs));
    }
    assert(close(rf, ref_full));
    for (std::size_t ij = 0; ij < no * nv; ++ij) {
      double s = 0.0;
      for (std::size_t b = 0; b < nb; ++b) s += t3[b * no * nv + ij];
      assert(close(rl[ij], s));
    }
    for (std::size_t b = 0; b < nb; ++b)
      for (std::size_t j = 0; j < nv; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < no; ++i) s += t3[(b * no + i) * nv + j];
        assert(close(rm[b * nv + j], s));
      }
    // Empty reduction extent yields exact 0.0.
    const Extents z_sh{0, no, nv};
    std::vector<double> z_rl(no * nv, 7.0);
    assert(run_prog(z_sh, workspace_red_lead, evaluate_red_lead,
                    {{nullptr, 0}}, {{z_rl.data(), z_rl.size()}}) == Status::success);
    for (double v : z_rl) assert(v == 0.0);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    compile_args = [
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wshadow",
        "-Werror",
        "-I",
        str(tmp_path),
    ]
    if with_openmp:
        compile_args.append("-fopenmp")
    link_args = ("-fopenmp",) if with_openmp else ()
    exe = required_native_cxx.build_executable(
        [drv],
        tmp_path / f"aff_drv_{int(with_openmp)}",
        compile_args=tuple(compile_args),
        link_args=link_args,
    )
    run_env = (
        {**os.environ, "OMP_NUM_THREADS": "2"} if with_openmp else dict(os.environ)
    )
    subprocess.run([str(exe)], check=True, timeout=30, env=run_env)


def test_host_affine_large_full_reduce_bit_exact_with_openmp(
    tmp_path: Path, required_native_cxx: Any
) -> None:
    """Verify full scalar reduce_sum stays bit-exact between serial and OpenMP builds."""
    space = IndexSpace("m", "matrix", 2)
    idx = Index("m0", space)
    x = input_tensor("x", TensorSpec((idx,), role="input"))
    progs = {"red": Program({"out": reduce_sum(x, (0,))})}
    hdr = tmp_path / "large_red.hpp"
    hdr.write_text(
        emit_affine_host(progs, namespace="large_red", extents={"m": "nm"}),
        encoding="utf-8",
    )
    drv = tmp_path / "large_red_drv.cpp"
    drv.write_text(
        """#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "large_red.hpp"
int main() {
  using namespace large_red;
  const std::size_t n = 40000;
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; ++i)
    x[i] = std::sin(0.123456789 * static_cast<double>(i + 1)) * (i % 2 ? 1e3 : -1e-2);
  const Extents sh{n};
  std::size_t bytes = 0;
  if (!workspace_red(sh, bytes)) return 1;
  std::vector<double> arena(bytes / sizeof(double) + 1, 0.0);
  double out = 0.0;
  std::vector<Input> ins{{x.data(), x.size()}};
  std::vector<Output> outs{{&out, 1}};
  if (evaluate_red(sh, ins, outs, arena) != Status::success) return 2;
  std::uint64_t bits = 0;
  std::memcpy(&bits, &out, sizeof(bits));
  std::cout << bits << "\\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    common_args = [
        "-std=c++20",
        "-O2",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(tmp_path),
    ]
    exe_seq = required_native_cxx.build_executable(
        [drv], tmp_path / "large_red_seq", compile_args=tuple(common_args)
    )
    exe_omp = required_native_cxx.build_executable(
        [drv],
        tmp_path / "large_red_omp",
        compile_args=(*common_args, "-fopenmp"),
        link_args=("-fopenmp",),
    )
    seq_bits = subprocess.run(
        [str(exe_seq)], check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()
    omp_bits = subprocess.run(
        [str(exe_omp)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "OMP_NUM_THREADS": "4"},
    ).stdout.strip()
    assert seq_bits == omp_bits
