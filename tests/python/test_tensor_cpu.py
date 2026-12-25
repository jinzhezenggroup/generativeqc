"""Executable CPU TensorIR subset: independent algebra and hostile ABI gates."""

import ctypes as ct
import typing
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.native_runtime import compile_runtime_bundle
from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    Symmetry,
    TensorSpec,
    add,
    broadcast,
    cast,
    constant,
    divide,
    einsum,
    execute,
    exp,
    gather,
    indexed_gather,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    slice_tensor,
    stop_gradient,
    transpose,
)
from generativeqc_compiler.tensor.cpu import NativeTensorProgram, emit_cpu


def tensor(
    name: typing.Any,
    shape: typing.Any,
    dtype: typing.Any = "float64",
    symmetries: typing.Any = (),
) -> typing.Any:
    return input_tensor(
        name,
        TensorSpec(
            tuple(
                Index(chr(105 + k), IndexSpace("space" + str(n), "batch", n))
                for k, n in enumerate(shape)
            ),
            dtype=dtype,
            role="input",
            symmetries=tuple(symmetries),
        ),
    )


def native(
    program: typing.Any, tmp_path: typing.Any, **kwargs: typing.Any
) -> typing.Any:
    return NativeTensorProgram(
        program, compiler=CppCompilerAdapter(Path("c++")), cache=tmp_path, **kwargs
    )


@pytest.mark.parametrize("size", [0, 3])
def test_reductions_einsums_and_detached_outputs(
    tmp_path: typing.Any, size: typing.Any
) -> None:
    a, b = tensor("a", (2, size)), tensor("b", (size, 4))
    contracted = einsum("ij,jk->ki", a, b, coefficient="-1/2")
    program = Program({"matrix": contracted, "total": reduce_sum(contracted, (0, 1))})
    executor = native(program, tmp_path)
    av = np.arange(2 * size, dtype=float).reshape(2, size)[:, ::-1]
    bv = np.arange(size * 4, dtype=float).reshape(size, 4)
    result = executor.execute({"a": av, "b": bv})
    np.testing.assert_array_equal(result["matrix"], -0.5 * (av @ bv).T)
    assert result["total"] == result["matrix"].sum()
    with pytest.raises(ValueError):
        result["matrix"].flags.writeable = True
    replay = native(Program.loads(program.dumps()), tmp_path)
    assert executor.identity == replay.identity
    assert executor.artifact.library == replay.artifact.library
    other = native(
        Program(dict(program.outputs), provenance={"different_plan": True}), tmp_path
    )
    # Descriptive provenance shares exact prepared code and its verified binary.
    assert executor.identity == other.identity
    assert executor.artifact.library == other.artifact.library
    reused = other.execute({"a": av, "b": bv})
    for name in result:
        np.testing.assert_array_equal(reused[name], result[name])


def test_two_tensor_programs_share_one_native_runtime_bundle(
    tmp_path: typing.Any,
) -> None:
    a = tensor("a", (3,))
    programs = (
        Program({"out": add(a, a)}),
        Program({"out": multiply(a, a)}),
    )
    paths = []
    resources = []
    for index, program in enumerate(programs):
        source, resource = emit_cpu(program, symbol=f"tensor_cpu_bundle_{index}")
        path = tmp_path / f"program_{index}.cpp"
        path.write_text(source)
        paths.append(path)
        resources.append(resource)

    header = asset_path("src/tensor/cpu_runtime.hpp")
    artifact = compile_runtime_bundle(
        CppCompilerAdapter(Path("c++")),
        tmp_path / "bundle-cache",
        paths,
        headers=(header,),
        options=("-ffp-contract=off", f"-I{header.parent}"),
    )
    library = ct.CDLL(str(artifact.library))
    values = np.arange(3, dtype=np.float64)
    ptr = lambda value: value.ctypes.data_as(ct.POINTER(ct.c_double))
    for index, expected in enumerate((2 * values, values * values)):
        call = getattr(library, f"tensor_cpu_bundle_{index}")
        call.argtypes = [
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.c_size_t,
        ]
        call.restype = ct.c_int
        output = np.empty(resources[index]["output_count"], dtype=np.float64)
        assert (
            call(ptr(values), values.size, ptr(output), output.size, 8 * 1024 * 1024)
            == 0
        )
        np.testing.assert_array_equal(output, expected)


def test_custom_native_entry_symbol_is_explicit_and_checked(
    tmp_path: typing.Any,
) -> None:
    a = tensor("a", (3,))
    program = Program({"a": add(a, a)})
    executor = NativeTensorProgram(
        program,
        compiler=CppCompilerAdapter(Path("c++")),
        cache=tmp_path,
        symbol="tensor_cpu_response_7",
    )
    np.testing.assert_array_equal(
        executor.execute({"a": np.arange(3, dtype=float)})["a"], [0.0, 2.0, 4.0]
    )
    source, _ = emit_cpu(program, symbol="tensor_cpu_response_8")
    assert 'extern "C" int tensor_cpu_response_8(' in source
    for symbol in ("", "7tensor", "tensor-cpu"):
        with pytest.raises(ValueError, match="C identifier"):
            emit_cpu(program, symbol=symbol)


def test_ordinary_pointwise_arithmetic(tmp_path: typing.Any) -> None:
    a, b = tensor("a", (4,)), tensor("b", (4,))
    executor = native(
        Program({"value": add(multiply(a, b), a, coefficients=(2, -3))}), tmp_path
    )
    av, bv = np.arange(4, dtype=float), np.arange(4, dtype=float) + 2
    np.testing.assert_array_equal(
        executor.execute({"a": av, "b": bv})["value"], 2 * av * bv - 3 * av
    )


def test_views_indexing_division_and_broadcast_match_interpreter(
    tmp_path: typing.Any,
) -> None:
    o, v = IndexSpace("o", "occupied", 3), IndexSpace("v", "virtual", 4)
    i, a = Index("i", o), Index("a", v)
    x = input_tensor("x", TensorSpec((i, a), role="input"))
    y = input_tensor("y", TensorSpec((i, a), role="input"))
    tile = slice_tensor(x, ((1, 3), (1, 4)))
    selected = gather(tile, 1, (2, 0, 2))
    reduced = reduce_sum(selected, (1,))
    batch = Index("batch", IndexSpace("batch", "batch", 2))
    expanded = broadcast(reduced, (batch, reduced.spec.indices[0]), (1,))
    permuted = transpose(selected, (1, 0))
    flat_axis = Index("flat", IndexSpace("flat", "batch", 6))
    flat = reshape(permuted, (flat_axis,))
    reordered = broadcast(x, (a, batch, i), (2, 0))
    program = Program(
        {
            "selected": selected,
            "expanded": expanded,
            "flat": flat,
            "reordered": reordered,
            "quotient": divide(x, y),
        }
    )
    xv = np.arange(24.0).reshape(3, 8)[:, ::-2]
    yv = np.arange(12.0).reshape(3, 4) + 1
    feeds = {"x": xv, "y": yv}
    expected = execute(program, feeds).outputs
    actual = native(program, tmp_path).execute(feeds)
    for output_name in program.outputs:
        np.testing.assert_array_equal(actual[output_name], expected[output_name])


def test_ragged_and_scaled_bilinear_match_interpreter(tmp_path: typing.Any) -> None:
    shell = Index("s", IndexSpace("shell", "shell", 3))
    orbital = Index("p", IndexSpace("orbital", "orbital", 5))
    segment = Index("g", IndexSpace("segment", "batch", 3))
    shells = input_tensor("shells", TensorSpec((shell,), role="input"))
    values = input_tensor("values", TensorSpec((orbital,), role="input"))
    mapping = (0, 0, 1, 2, 2)
    gathered = indexed_gather(shells, 0, mapping, orbital)
    scattered = scatter_add(values, 0, mapping, shell)
    segmented = segment_sum(values, 0, (0, 2, 2, 5), segment)
    nodes = [
        input_tensor(name, TensorSpec((orbital,), role="input"))
        for name in ("a", "b", "c", "d", "e", "f")
    ]
    safe = scaled_bilinear(*nodes)
    program = Program(
        {
            "gathered": gathered,
            "scattered": scattered,
            "segmented": segmented,
            "safe": safe,
        }
    )
    feeds = {
        "shells": np.array([2.0, -1.0, 4.0]),
        "values": np.array([1.0, 2.0, -3.0, 4.0, 5.0]),
        "a": np.array([1.0, 3.0, 5.0, 7.0, 11.0]),
        "b": np.array([2.0, -2.0, 4.0, 8.0, 3.0]),
        "c": np.array([0.5, 1.0, -2.0, 6.0, 4.0]),
        "d": np.array([1.0, -3.0, 2.0, 1.0, 5.0]),
        "e": np.array([2.0, 3.0, 4.0, 5.0, 6.0]),
        "f": np.array([7.0, 8.0, 9.0, 10.0, 11.0]),
    }
    expected = execute(program, feeds).outputs
    executor = native(program, tmp_path)
    actual = executor.execute(feeds)
    for output_name in program.outputs:
        np.testing.assert_allclose(
            actual[output_name], expected[output_name], rtol=2e-15, atol=1e-15
        )
    bad = dict(feeds)
    bad["e"] = np.array([2.0, 0.0, 4.0, 5.0, 6.0])
    with pytest.raises(ValueError, match="native CPU tensor evaluation failed"):
        executor.execute(bad)


def test_dense_symmetry_is_validated_not_rejected(tmp_path: typing.Any) -> None:
    i = Index("i", IndexSpace("o", "occupied", 2))
    j = Index("j", i.space)
    x = input_tensor(
        "x",
        TensorSpec((i, j), role="input", symmetries=(Symmetry((1, 0)),)),
    )
    program = Program({"x": x, "t": transpose(x, (1, 0))})
    executor = native(program, tmp_path)
    symmetric = np.array([[1.0, 2.0], [2.0, 3.0]])
    result = executor.execute({"x": symmetric})
    np.testing.assert_array_equal(result["x"], symmetric)
    np.testing.assert_array_equal(result["t"], symmetric.T)
    with pytest.raises(ValueError, match="declared symmetry"):
        executor.execute({"x": np.array([[1.0, 2.0], [3.0, 4.0]])})


def test_scaled_bilinear_extreme_products_match_stable_interpreter(
    tmp_path: typing.Any,
) -> None:
    axis = Index("i", IndexSpace("case", "batch", 3))
    nodes = [
        input_tensor(name, TensorSpec((axis,), role="input"))
        for name in ("a", "b", "c", "d", "e", "f")
    ]
    program = Program({"out": scaled_bilinear(*nodes)})
    high = 1.0e300
    low = 1.0e-300
    feeds = {
        "a": np.array([high, low, high]),
        "b": np.array([high, low, low]),
        "c": np.array([high, low, 0.5]),
        "d": np.array([np.nextafter(high, 0.0), np.nextafter(low, 0.0), 1.0]),
        "e": np.array([high, low, 1.0e200]),
        "f": np.array([high, low, 1.0e-200]),
    }
    expected = execute(program, feeds).outputs["out"]
    actual = native(program, tmp_path).execute(feeds)["out"]
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0)


def test_preallocation_and_semantic_rejection(tmp_path: typing.Any) -> None:
    a = tensor("a", (3,))
    for program, message in (
        (Program({"a": tensor("a", (3,), "float32")}), "float64"),
        (
            Program({"a": cast(a, "float32")}),
            "unsupported",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            emit_cpu(program)
    with pytest.raises(ValueError, match="budget"):
        emit_cpu(Program({"a": a}), max_bytes=1)
    with pytest.raises(ValueError, match="budget"):
        emit_cpu(Program({"a": tensor("a", (10**12,))}))
    with pytest.raises(ValueError, match="budget"):
        emit_cpu(Program({"a": reduce_sum(a, (0,))}), max_work=1)
    with pytest.raises(TypeError, match="CPU compiler"):
        NativeTensorProgram(Program({"a": a}), compiler=object(), cache=tmp_path)
    for budget in (-1, True, 2**64):
        with pytest.raises(ValueError):
            emit_cpu(Program({"a": a}), max_bytes=budget)


def test_invalid_feeds_and_late_native_overflow_are_transactional(
    tmp_path: typing.Any,
) -> None:
    a = tensor("a", (3,))
    executor = native(Program({"a": multiply(a, a)}), tmp_path)
    for bad in (
        {},
        {"a": np.ones(2)},
        {"a": np.ones(3, dtype=np.float32)},
        {"a": np.array([1.0, np.nan, 2.0])},
    ):
        with pytest.raises(ValueError):
            executor.execute(bad)
    ptr = lambda a: a.ctypes.data_as(ct.POINTER(ct.c_double))
    values = np.array([1.0, 2.0, 1e200])
    output = np.full(3, 42.0)
    for ni, no, budget in (
        (3, 3, executor.max_bytes),
        (2, 3, executor.max_bytes),
        (2**64 - 1, 3, executor.max_bytes),
        (3, 3, 0),
        (3, 2, executor.max_bytes),
    ):
        assert executor.call(ptr(values), ni, ptr(output), no, budget) != 0
        np.testing.assert_array_equal(output, 42.0)
    values[2] = np.nan
    assert executor.call(ptr(values), 3, ptr(output), 3, executor.max_bytes) != 0
    np.testing.assert_array_equal(output, 42.0)
    np.testing.assert_array_equal(
        executor.execute({"a": np.arange(3, dtype=float)})["a"], [0, 1, 4]
    )


def test_native_source_generation_does_not_probe_runtime_or_compilers() -> None:
    import subprocess
    import sys

    source = r"""
import importlib.abc
import sys
import ctypes
import subprocess
class BlockRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'generativeqc', 'pyscf', 'cupy', 'torch'}:
            raise AssertionError('unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, BlockRuntime())
def blocked(*args, **kwargs):
    raise AssertionError('generation probed a runtime or compiler')
ctypes.CDLL = blocked
subprocess.run = blocked
subprocess.Popen = blocked
subprocess.check_output = blocked
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.stationary_gradient import (
    StationaryGradientPlan, StationaryMeanField, SCF_POINT_MODEL,
)
from generativeqc_compiler.tensor.cpu import emit_cpu
from generativeqc_compiler.xc.grid_native import emit_grid_contraction
plan = StationaryGradientPlan(resolve_method('PBE'), StationaryMeanField(SCF_POINT_MODEL))
program = plan.integral_block('coulomb', terms=3).weights
first = emit_cpu(program)
assert first == emit_cpu(program)
assert 'tensor_cpu' in first[0]
first = emit_grid_contraction(3)
assert first == emit_grid_contraction(3)
assert 'grid_contract' in first
assert 'namespace generativeqc_grid_adjoint {' in first
assert 'grid_response_adjoint.hpp' not in first
"""
    subprocess.run(
        [sys.executable, "-c", source],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_arena_liveness_reuse_fusion_and_intermediate_nonfinite_gate(
    tmp_path: Path,
) -> None:
    """Verify arena liveness reuse, elementwise+broadcast+reduce fusion, and fail-closed checks."""
    n = 64
    x = tensor("x", (n, n))
    y = tensor("y", (n, n))
    v = tensor("v", (n,))
    c_one = constant((1,) * (n * n), TensorSpec(x.spec.indices, role="constant"))
    b_v = broadcast(v, x.spec.indices, (1,))
    # Multi-stage elementwise + broadcast + uniform constant + full reduce chain
    s1 = add(x, y, coefficients=(1, -1))
    s2 = multiply(s1, b_v)
    s3 = add(s2, c_one, coefficients=(2, 1))
    total = reduce_sum(s3, (0, 1))
    # Also chain multiple non-fusible transposes to exercise liveness slot reuse
    t1 = transpose(x, (1, 0))
    t2 = transpose(add(t1, y), (1, 0))
    t3 = transpose(add(t2, x), (1, 0))
    t4 = transpose(add(t3, y), (1, 0))
    program = Program({"total": total, "final": t4})
    executor = native(program, tmp_path / "liveness")

    # Naive monotonic arena would allocate every live node (inputs + constant +
    # intermediates). Direct inputs + fusion + liveness reuse must shrink
    # arena workspace to less than a quarter of naive monotonic workspace.
    ni = executor.resources["input_count"]
    no = executor.resources["output_count"]
    naive_workspace = sum(node.spec.size for node in executor.program.live_nodes)
    actual_workspace = (executor.resources["required_bytes"] // 8) - (2 * ni + 4 * no)
    assert actual_workspace < naive_workspace // 4

    rng = np.random.default_rng(8801)
    xv = rng.normal(size=(n, n))
    yv = rng.normal(size=(n, n))
    vv = rng.normal(size=(n,))
    actual = executor.execute({"x": xv, "y": yv, "v": vv})
    expected = execute(program, {"x": xv, "y": yv, "v": vv}).outputs
    np.testing.assert_allclose(
        actual["total"], expected["total"], rtol=1e-14, atol=1e-14
    )
    np.testing.assert_array_equal(actual["final"], expected["final"])

    # Critical fail-closed invariant: fusing `divide(1.0, exp(x))` must STILL
    # reject intermediate overflow `exp(1000.0) == +Inf` even though `1.0 / +Inf == 0.0`!
    xs = tensor("x", (4,))
    ones = constant((1, 1, 1, 1), TensorSpec(xs.spec.indices, role="constant"))
    overflow_prog = Program({"out": divide(ones, exp(xs))})
    overflow_exec = native(overflow_prog, tmp_path / "overflow_fusion")
    np.testing.assert_allclose(
        overflow_exec.execute({"x": np.array([0.0, 1.0, -1.0, 2.0])})["out"],
        1.0 / np.exp(np.array([0.0, 1.0, -1.0, 2.0])),
        rtol=1e-15,
        atol=0.0,
    )
    with pytest.raises(ValueError, match="native CPU tensor evaluation failed"):
        overflow_exec.execute({"x": np.array([0.0, 1000.0, 0.0, 0.0])})

    # Full reduction over fused elementwise multiply must match exact serial
    # row-major FP64 accumulation order bit-for-bit.
    full_red = Program({"out": reduce_sum(multiply(x, y), (0, 1))})
    full_red_exec = native(full_red, tmp_path / "full_red")
    actual_fr = full_red_exec.execute({"x": xv, "y": yv})["out"]
    exact_01 = 0.0
    for r_idx in range(n):
        for c_idx in range(n):
            exact_01 += float(xv[r_idx, c_idx] * yv[r_idx, c_idx])
    np.testing.assert_array_equal(actual_fr, np.asarray(exact_01))
    np.testing.assert_allclose(
        actual_fr, execute(full_red, {"x": xv, "y": yv}).outputs["out"], rtol=1e-14
    )


def test_zero_copy_reshape_stop_gradient_and_tiled_transpose_parity(
    tmp_path: Path,
) -> None:
    """Zero-copy reshape/stop_gradient aliasing and 32x32/coalesced transposes stay exact."""
    x = tensor("x", (37, 41))
    b = tensor("b", (2, 35, 39))
    t4 = tensor("t4", (2, 3, 4, 5))
    flat_ax = Index("f", IndexSpace("flat", "batch", 37 * 41))
    c_u = constant((3,) * (37 * 41), TensorSpec((flat_ax,), role="constant"))
    sg_in = stop_gradient(x)
    rs_in = reshape(sg_in, (flat_ax,))
    tr2 = transpose(x, (1, 0))
    tr3 = transpose(b, (0, 2, 1))
    tr4_coal = transpose(t4, (2, 3, 0, 1))
    tr4_gen = transpose(t4, (3, 1, 2, 0))
    program = Program(
        {
            "rs_in": rs_in,
            "sg_const": stop_gradient(c_u),
            "tr2": tr2,
            "tr3": tr3,
            "tr4_coal": tr4_coal,
            "tr4_gen": tr4_gen,
        }
    )
    executor = native(program, tmp_path, max_bytes=32 << 20)
    rng = np.random.default_rng(8802)
    feeds = {
        "x": rng.normal(size=(37, 41)),
        "b": rng.normal(size=(2, 35, 39)),
        "t4": rng.normal(size=(2, 3, 4, 5)),
    }
    actual = executor.execute(feeds)
    expected = execute(program, feeds).outputs
    for name, exp_val in expected.items():
        np.testing.assert_array_equal(actual[name], exp_val)
        assert not np.shares_memory(actual[name], feeds["x"])
        with pytest.raises(ValueError):
            actual[name].flags.writeable = True


def test_gemm_orientations_direct_swap_tiled_perm_and_overflow_gates(
    tmp_path: Path,
) -> None:
    """Test multi-tile GEMM (NN/NT/TN/TT/swapped/batched/GEMV/dot/self-alias), permuted 4D/5D, and overflow."""
    m_sp = IndexSpace("m", "ao", 71)
    k_sp = IndexSpace("k", "ao", 67)
    n_sp = IndexSpace("n", "ao", 73)
    q_sp = IndexSpace("q", "batch", 2)
    i, j, k, q = Index("i", m_sp), Index("j", n_sp), Index("k", k_sp), Index("q", q_sp)
    A = input_tensor("A", TensorSpec((i, k), role="input"))
    B = input_tensor("B", TensorSpec((k, j), role="input"))
    AT = input_tensor("AT", TensorSpec((k, i), role="input"))
    BT = input_tensor("BT", TensorSpec((j, k), role="input"))
    vk = input_tensor("vk", TensorSpec((k,), role="input"))
    ba = input_tensor("ba", TensorSpec((q, i, k), role="input"))
    bb = input_tensor("bb", TensorSpec((q, k, j), role="input"))
    o_sp = IndexSpace("o", "occupied", 5)
    v_sp = IndexSpace("v", "virtual", 7)
    oi, oj, ok = Index("oi", o_sp), Index("oj", o_sp), Index("ok", o_sp)
    va, vb, vc = Index("va", v_sp), Index("vb", v_sp), Index("vc", v_sp)
    T1 = input_tensor("T1", TensorSpec((oi, va, oj, vb), role="input"))
    T2 = input_tensor("T2", TensorSpec((oj, vb, ok, vc), role="input"))
    B5a = input_tensor("B5a", TensorSpec((q, oi, va, oj, vb), role="input"))
    B5b = input_tensor("B5b", TensorSpec((q, oj, vb, ok, vc), role="input"))

    program = Program(
        {
            "nn": einsum("ik,kj->ij", A, B, coefficient="3/2"),
            "nt": einsum("ik,jk->ij", A, BT, coefficient="-1/4"),
            "tn": einsum("ki,kj->ij", AT, B),
            "tt": einsum("ki,jk->ij", AT, BT),
            "swap_nn": einsum("ik,kj->ji", A, B, coefficient="-1/2"),
            "self_nt": einsum("ik,jk->ij", A, A),
            "gemv_n": einsum("ik,k->i", A, vk),
            "gemv_t": einsum("ki,k->i", AT, vk),
            "gemv_rn": einsum("k,kj->j", vk, B),
            "gemv_rt": einsum("k,jk->j", vk, BT),
            "dot": einsum("k,k->", vk, vk),
            "bgemm": einsum("qik,qkj->qij", ba, bb),
            "bgemm_swap": einsum("qik,qkj->qji", ba, bb, coefficient="2/3"),
            "perm4": einsum("iajb,jbkc->ikac", T1, T2, coefficient="-3/4"),
            "perm5": einsum("qiajb,qjbkc->qikac", B5a, B5b, coefficient="1/2"),
        }
    )
    executor = native(
        program, tmp_path / "gemm_all", max_bytes=128 << 20, max_work=10**9
    )
    rng = np.random.default_rng(8803)
    feeds = {
        "A": rng.normal(size=(71, 67)),
        "B": rng.normal(size=(67, 73)),
        "AT": rng.normal(size=(67, 71)),
        "BT": rng.normal(size=(73, 67)),
        "vk": rng.normal(size=(67,)),
        "ba": rng.normal(size=(2, 71, 67)),
        "bb": rng.normal(size=(2, 67, 73)),
        "T1": rng.normal(size=(5, 7, 5, 7)),
        "T2": rng.normal(size=(5, 7, 5, 7)),
        "B5a": rng.normal(size=(2, 5, 7, 5, 7)),
        "B5b": rng.normal(size=(2, 5, 7, 5, 7)),
    }
    actual = executor.execute(feeds)
    expected = execute(program, feeds).outputs
    for name, exp_val in expected.items():
        np.testing.assert_allclose(actual[name], exp_val, rtol=1e-13, atol=1e-13)

    # Overflow inside GEMM and tiled_perm must fail closed with non-zero error.
    ov_gemm = native(Program({"c": einsum("ik,kj->ij", A, B)}), tmp_path / "ov_gemm")
    with pytest.raises(ValueError, match="native CPU tensor evaluation failed"):
        ov_gemm.execute({"A": np.full((71, 67), 1e200), "B": np.full((67, 73), 1e200)})
    ov_perm = native(
        Program({"c": einsum("iajb,jbkc->ikac", T1, T2)}), tmp_path / "ov_perm"
    )
    with pytest.raises(ValueError, match="native CPU tensor evaluation failed"):
        ov_perm.execute(
            {"T1": np.full((5, 7, 5, 7), 1e200), "T2": np.full((5, 7, 5, 7), 1e200)}
        )


def test_emitted_cpu_sources_compile_cleanly_under_strict_warnings(
    tmp_path: Path,
) -> None:
    """Generated untyped and typed sources must pass -Wall -Wextra -Werror -Wshadow."""
    import subprocess

    from generativeqc.experimental import array_api as xp

    o = IndexSpace("o", "occupied", 4)
    v = IndexSpace("v", "virtual", 5)
    i, j = Index("i", o), Index("j", o)
    a, b = Index("a", v), Index("b", v)
    x = input_tensor("x", TensorSpec((i, a), role="input"))
    y = input_tensor("y", TensorSpec((i, a), role="input"))
    t4 = input_tensor("t4", TensorSpec((i, a, j, b), role="input"))
    v1 = input_tensor("v1", TensorSpec((a,), role="input"))
    c_u = constant((2,) * 5, TensorSpec((a,), role="constant"))
    prog = Program(
        {
            "gemm": einsum("ia,ja->ij", x, y),
            "perm": einsum("iajb,jbkc->ikac", t4, t4),
            "fused": add(
                multiply(x, broadcast(v1, (i, a), (1,))), broadcast(c_u, (i, a), (1,))
            ),
            "fused_red": reduce_sum(multiply(x, broadcast(v1, (i, a), (1,))), (0, 1)),
            "sl": slice_tensor(t4, ((1, 3), (0, 5), (0, 4), (1, 4))),
            "gath": gather(x, 1, (4, 2, 0)),
            "scat": scatter_add(
                x, 1, (0, 0, 1, 2, 2), Index("s", IndexSpace("s", "batch", 3))
            ),
            "seg": segment_sum(
                x, 1, (0, 2, 5), Index("g", IndexSpace("g", "batch", 2))
            ),
            "tr": transpose(t4, (2, 3, 0, 1)),
            "trace": einsum("ii->", einsum("ia,ja->ij", x, y)),
        }
    )
    typed_prog = xp.compile(
        lambda u, w: {
            "cat": xp.concat((u, w), axis=0),
            "sel": xp.where(u > w, u + 1.0, w * 2.0),
            "mask": xp.logical_and(u > 0.0, w < 5.0),
        }
    ).lower(np.ones((3, 4)), np.zeros((3, 4)))
    header = asset_path("src/tensor/cpu_runtime.hpp")
    for label, candidate in (("untyped", prog), ("typed", typed_prog)):
        source, _ = emit_cpu(candidate, max_bytes=32 << 20)
        cpp_path = tmp_path / f"strict_warn_{label}.cpp"
        cpp_path.write_text(source)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wshadow",
                "-ffp-contract=off",
                f"-I{header.parent}",
                "-c",
                str(cpp_path),
                "-o",
                str(tmp_path / f"strict_warn_{label}.o"),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
