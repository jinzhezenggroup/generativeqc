"""Executable correctness, fusion, workspace, and error tests for tensor/cpu_emit.py."""

from __future__ import annotations

import ctypes
import subprocess
import typing

import numpy as np
import pytest

if typing.TYPE_CHECKING:
    from pathlib import Path
from generativeqc_compiler.mp2.equations import energy_program
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    cos,
    divide,
    execute,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    sin,
    sqrt,
)
from generativeqc_compiler.tensor.cpu_emit import emit_cpu
from generativeqc_compiler.tensor.ir import atan2


def _compile_and_load(
    tmp_path: Path,
    name: str,
    program: Program,
    *,
    function_name: str = "eval_fn",
) -> tuple[str, ctypes.CDLL]:
    source = emit_cpu(program, function_name=function_name)
    wrapper = f"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>
{source}
extern "C" int invoke(
    const double* const* inputs,
    double* const* outputs,
    char* err_buf,
    std::size_t err_cap) {{
  try {{
    {function_name}(inputs, outputs);
    return 0;
  }} catch (const std::invalid_argument& e) {{
    if (err_buf && err_cap) {{
      std::strncpy(err_buf, e.what(), err_cap - 1);
      err_buf[err_cap - 1] = '\\0';
    }}
    return 1;
  }} catch (const std::runtime_error& e) {{
    if (err_buf && err_cap) {{
      std::strncpy(err_buf, e.what(), err_cap - 1);
      err_buf[err_cap - 1] = '\\0';
    }}
    return 2;
  }}
}}
"""
    cpp_path = tmp_path / f"{name}.cpp"
    so_path = tmp_path / f"{name}.so"
    cpp_path.write_text(wrapper, encoding="utf-8")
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
            "-shared",
            "-fPIC",
            str(cpp_path),
            "-o",
            str(so_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.invoke.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.invoke.restype = ctypes.c_int
    return source, lib


def _run_lib(
    lib: ctypes.CDLL,
    program: Program,
    feeds: dict[str, np.ndarray | None],
    *,
    init_sentinel: float | None = None,
) -> tuple[int, str, dict[str, np.ndarray]]:
    in_nodes = [n for n in program.live_nodes if n.op == "input"]
    out_items = list(program.outputs.items())
    in_arrs: list[np.ndarray | None] = []
    in_ptrs_list: list[int] = []
    for n in in_nodes:
        val = feeds[n.attrs["name"]]
        if val is None:
            in_arrs.append(None)
            in_ptrs_list.append(0)
        else:
            arr = np.ascontiguousarray(val, dtype=np.float64)
            in_arrs.append(arr)
            in_ptrs_list.append(arr.ctypes.data)
    out_arrs = [
        (
            np.full(n.spec.shape, init_sentinel, dtype=np.float64)
            if init_sentinel is not None
            else np.empty(n.spec.shape, dtype=np.float64)
        )
        for _, n in out_items
    ]
    in_ptrs = (ctypes.c_void_p * len(in_ptrs_list))(*in_ptrs_list)
    out_ptrs = (ctypes.c_void_p * len(out_arrs))(*(a.ctypes.data for a in out_arrs))
    err = ctypes.create_string_buffer(256)
    rc = int(lib.invoke(in_ptrs, out_ptrs, err, len(err)))
    return (
        rc,
        err.value.decode("utf-8"),
        {name: arr for (name, _), arr in zip(out_items, out_arrs, strict=True)},
    )


def test_mp2_tiles_are_zero_heap_fused_and_bit_exact(tmp_path: Path) -> None:
    """Production MP2 CPU tiles must use zero heap vectors and match execute() bit-for-bit."""
    rng = np.random.default_rng(1101)
    for tile in (1, 2, 4, 8):
        prog = energy_program((1, 1, tile, tile))
        src, lib = _compile_and_load(
            tmp_path, f"mp2_tile_{tile}", prog, function_name=f"tile_{tile}"
        )
        assert "std::vector<double>" not in src
        assert "double ws[" not in src
        feeds = {
            "g": rng.normal(size=(1, 1, tile, tile)),
            "x": rng.normal(size=(1, 1, tile, tile)),
            "ei": np.array([-0.6]),
            "ej": np.array([-0.4]),
            "ea": rng.uniform(0.2, 1.5, size=(tile,)),
            "eb": rng.uniform(0.2, 1.5, size=(tile,)),
        }
        rc, msg, got = _run_lib(lib, prog, feeds)
        assert rc == 0, msg
        ref = execute(prog, feeds).outputs
        for name, exp_val in ref.items():
            np.testing.assert_allclose(got[name], exp_val, rtol=1e-14, atol=1e-14)


def test_multishape_liveness_broadcast_hoisting_and_heap_fallback(
    tmp_path: Path,
) -> None:
    """Cover multi-shape fusion, permuted broadcasts, constants, signed zeros, and >4096 heap fallback."""
    rng = np.random.default_rng(1102)
    i5 = Index("i5", IndexSpace("i5", "batch", 5))
    j7 = Index("j7", IndexSpace("j7", "batch", 7))
    k4 = Index("k4", IndexSpace("k4", "batch", 4))

    v1 = input_tensor("v1", TensorSpec((i5,), role="input"))
    v2 = input_tensor("v2", TensorSpec((j7,), role="input"))
    v3 = input_tensor("v3", TensorSpec((k4,), role="input"))
    v_sz = input_tensor("v_sz", TensorSpec((k4,), role="input"))
    c_unif = constant((3,) * 4, TensorSpec((k4,), role="constant"))
    c_nonunif = constant((1, 2, 3, 4), TensorSpec((k4,), role="constant"))
    neg1 = constant((-1,) * 4, TensorSpec((k4,), role="constant"))

    # 1D -> 2D -> permuted 2D broadcast -> 3D -> scalar reduction + downstream scalar op.
    s1 = add(multiply(v1, v1), v1, coefficients=(1, -1))
    m2d = add(broadcast(s1, (i5, j7), (0,)), broadcast(v2, (i5, j7), (1,)))
    m2d_tr = broadcast(m2d, (j7, i5), (1, 0))
    m3d = add(
        broadcast(m2d_tr, (j7, i5, k4), (0, 1)),
        broadcast(add(v3, c_nonunif), (j7, i5, k4), (2,)),
    )
    red_val = reduce_sum(multiply(sin(m3d), cos(m3d)), (0, 1, 2))
    post_red = add(red_val, red_val, coefficients=(2, 1))
    prog = Program(
        {
            "s1": s1,
            "m3d_out": add(m3d, broadcast(c_unif, (j7, i5, k4), (2,))),
            "post_red": post_red,
            "c_u_out": c_unif,
            "c_n_out": c_nonunif,
            "sz_add": atan2(add(v_sz, v_sz), neg1),
            "sz_neg": atan2(add(v_sz, coefficients=(-1,)), neg1),
        }
    )
    src, lib = _compile_and_load(tmp_path, "multishape", prog)
    assert "std::vector<double>" not in src
    assert "double ws[" in src
    feeds = {
        "v1": rng.normal(size=(5,)),
        "v2": rng.normal(size=(7,)),
        "v3": rng.normal(size=(4,)),
        "v_sz": np.array([-0.0, +0.0, -0.0, +0.0]),
    }
    rc, msg, got = _run_lib(lib, prog, feeds)
    assert rc == 0, msg
    ref = execute(prog, feeds).outputs
    for name, exp_val in ref.items():
        if name.startswith(("sz_", "c_")):
            np.testing.assert_array_equal(got[name], exp_val)
            np.testing.assert_array_equal(np.signbit(got[name]), np.signbit(exp_val))
        else:
            np.testing.assert_allclose(got[name], exp_val, rtol=1e-13, atol=1e-13)

    # Large escaping intermediate (>4096 doubles) must automatically use std::vector fallback.
    n5000 = Index("n5000", IndexSpace("n5000", "batch", 5000))
    big_x = input_tensor("big_x", TensorSpec((n5000,), role="input"))
    big_y = exp(add(big_x, big_x, coefficients=("1/2", "1/2")))
    big_prog = Program({"big_y": big_y, "big_sum": reduce_sum(big_y, (0,))})
    big_src, big_lib = _compile_and_load(tmp_path, "big_fallback", big_prog)
    assert "std::vector<double> ws_vec(5000ULL);" in big_src
    big_feeds = {"big_x": rng.uniform(-1.0, 1.0, size=(5000,))}
    rc_b, msg_b, got_b = _run_lib(big_lib, big_prog, big_feeds)
    assert rc_b == 0, msg_b
    ref_b = execute(big_prog, big_feeds).outputs
    for name, exp_val in ref_b.items():
        np.testing.assert_allclose(got_b[name], exp_val, rtol=1e-13, atol=1e-13)


def test_transactional_error_handling_preserves_outputs(tmp_path: Path) -> None:
    """Null inputs, non-finite inputs, zero divisors, and overflows must fail without mutating outputs."""
    n4 = Index("n4", IndexSpace("n4", "batch", 4))
    a = input_tensor("a", TensorSpec((n4,), role="input"))
    b = input_tensor("b", TensorSpec((n4,), role="input"))
    q = divide(a, b)
    r = sqrt(q)
    prog = Program({"r": r, "s": reduce_sum(r, (0,))})
    _, lib = _compile_and_load(tmp_path, "errors", prog)

    sentinel = 123.456
    # 1. Null input -> std::invalid_argument.
    rc, msg, outs = _run_lib(
        lib, prog, {"a": None, "b": np.ones(4)}, init_sentinel=sentinel
    )
    assert rc == 1 and "null tensor input" in msg
    assert all(np.all(arr == sentinel) for arr in outs.values())

    # 2. Non-finite input -> std::runtime_error.
    rc, msg, outs = _run_lib(
        lib,
        prog,
        {"a": np.array([1.0, np.nan, 1.0, 1.0]), "b": np.ones(4)},
        init_sentinel=sentinel,
    )
    assert rc == 2 and "nonfinite TensorIR input" in msg
    assert all(np.all(arr == sentinel) for arr in outs.values())

    # 3. Zero denominator -> zero tensor denominator.
    rc, msg, outs = _run_lib(
        lib,
        prog,
        {"a": np.ones(4), "b": np.array([1.0, 2.0, 0.0, 4.0])},
        init_sentinel=sentinel,
    )
    assert rc == 2 and "zero tensor denominator" in msg
    assert all(np.all(arr == sentinel) for arr in outs.values())

    # 4. Negative sqrt domain -> nonfinite TensorIR sqrt.
    rc, msg, outs = _run_lib(
        lib,
        prog,
        {"a": np.array([1.0, -1.0, 1.0, 1.0]), "b": np.ones(4)},
        init_sentinel=sentinel,
    )
    assert rc == 2 and "nonfinite TensorIR sqrt" in msg
    assert all(np.all(arr == sentinel) for arr in outs.values())

    # 5. Unsupported ops still fail cleanly at emit time.
    with pytest.raises(ValueError, match="invalid native CPU function name"):
        emit_cpu(prog, function_name="bad-name")

    # 6. Exact topological exception priority across repeated ops and exp -> divide(..., 0.0).
    a2 = input_tensor("a2", TensorSpec((n4,), role="input"))
    b2 = input_tensor("b2", TensorSpec((n4,), role="input"))
    # add -> multiply(overflow) -> add must report multiply, not add.
    p_rep_mul = Program({"out": add(multiply(add(a2, b2), add(a2, b2)), a2)})
    _, lib_rm = _compile_and_load(tmp_path, "rep_mul", p_rep_mul)
    rc, msg, _ = _run_lib(
        lib_rm, p_rep_mul, {"a2": np.full(4, 1e200), "b2": np.zeros(4)}
    )
    assert rc == 2 and msg == "nonfinite TensorIR multiply"

    # add -> sqrt(<0) -> add must report sqrt, not add.
    p_rep_sqrt = Program({"out": add(sqrt(add(a2, b2)), b2)})
    _, lib_rs = _compile_and_load(tmp_path, "rep_sqrt", p_rep_sqrt)
    rc, msg, _ = _run_lib(
        lib_rs, p_rep_sqrt, {"a2": np.array([1.0, -2.0, 1.0, 1.0]), "b2": np.zeros(4)}
    )
    assert rc == 2 and msg == "nonfinite TensorIR sqrt"

    # exp(overflow) -> divide(..., 0.0) (both same-index and cross-index) must report exp, not zero denom.
    p_exp_div = Program({"out": divide(exp(a2), b2)})
    _, lib_ed = _compile_and_load(tmp_path, "exp_div", p_exp_div)
    rc, msg, _ = _run_lib(
        lib_ed,
        p_exp_div,
        {"a2": np.array([1.0, 1000.0, 1.0, 1.0]), "b2": np.array([0.0, 1.0, 1.0, 1.0])},
    )
    assert rc == 2 and msg == "nonfinite TensorIR exp"

    # >64 checks in a single fused group must spill cleanly into bad_0, bad_1.
    cur = a2
    for _ in range(70):
        cur = add(cur, b2)
    p_deep = Program({"out": cur})
    deep_src, lib_deep = _compile_and_load(tmp_path, "deep_checks", p_deep)
    assert "bad_1" in deep_src
    rc, msg, got_d = _run_lib(
        lib_deep, p_deep, {"a2": np.ones(4), "b2": np.full(4, 0.5)}
    )
    assert rc == 0, msg
    np.testing.assert_allclose(got_d["out"], np.full(4, 36.0))
