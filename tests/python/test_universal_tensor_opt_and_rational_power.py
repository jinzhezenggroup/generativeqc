"""Tests for universal TensorIR view/algebraic passes and shared rational-power lowering."""

from __future__ import annotations

import math
import shutil
import subprocess
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
)
from generativeqc_compiler.tensor.cpu_resident_emit import emit_cpu_resident_source
from generativeqc_compiler.tensor.cuda_emit import emit_cuda
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generativeqc_compiler.tensor.interpreter import execute
from generativeqc_compiler.tensor.ir import (
    broadcast,
    constant,
    divide,
    input_tensor,
    multiply,
    power,
    slice_tensor,
    stop_gradient,
    transpose,
)
from generativeqc_compiler.tensor.optimize import optimize
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.scalar_cpp import emit_scalar_cpp
from generativeqc_compiler.tensor.types import Index, IndexSpace, TensorSpec
from generativeqc_compiler.tensor.webgpu_emit import emit_webgpu_dynamic_bundle

if TYPE_CHECKING:
    from pathlib import Path


def test_optimize_collapses_view_broadcast_transpose_slice_sg() -> None:
    """Verify universal view canonicalization folds broadcast/transpose/slice chains."""
    s_a = IndexSpace("a", "orbital", 3)
    s_b = IndexSpace("b", "orbital", 4)
    s_c = IndexSpace("c", "orbital", 5)
    ia = Index("ia", s_a)
    ib = Index("ib", s_b)
    ic = Index("ic", s_c)

    x = input_tensor("x", TensorSpec((ia,), role="input"))
    b1 = broadcast(x, (ia, ib), (0,))
    b2 = broadcast(b1, (ia, ib, ic), (0, 1))
    # Transpose after nested broadcast folds directly into one broadcast.
    t = transpose(b2, (2, 0, 1))
    # Slicing only broadcast-inserted axes shrinks the broadcast directly.
    sl = slice_tensor(t, ((1, 4), (0, 3), (0, 2)))
    sg = stop_gradient(stop_gradient(x))

    prog = Program({"out": sl, "sg": sg})
    opt = optimize(prog)

    ops = [n.op for n in opt.live_nodes]
    assert "transpose" not in ops
    assert "slice" not in ops
    assert ops.count("broadcast") == 1
    assert ops.count("stop_gradient") == 1

    rng = np.random.default_rng(7)
    vx = rng.normal(size=(3,))
    ref = execute(prog, {"x": vx}).outputs
    got = execute(opt, {"x": vx}).outputs
    np.testing.assert_array_equal(got["out"], ref["out"])
    np.testing.assert_array_equal(got["sg"], ref["sg"])


def test_optimize_algebraic_broadcast_one_and_pow2_divide_bit_exact() -> None:
    """Verify broadcast(1) identity and exact power-of-two divide->multiply rewrite."""
    s_m = IndexSpace("m", "orbital", 4)
    s_n = IndexSpace("n", "orbital", 6)
    i = Index("i", s_m)
    j = Index("j", s_n)
    x = input_tensor("x", TensorSpec((i, j), role="input"))

    one = broadcast(constant(1), (i, j), ())
    two = broadcast(constant(2), (i, j), ())
    neg_quarter = broadcast(constant(Fraction(-1, 4)), (i, j), ())
    three = broadcast(constant(3), (i, j), ())

    prog = Program(
        {
            "mul_one": multiply(x, one),
            "div_one": divide(x, one),
            "div_two": divide(x, two),
            "div_neg_q": divide(x, neg_quarter),
            "div_three": divide(x, three),
        }
    )
    opt = optimize(prog)

    assert opt.outputs["mul_one"] == opt.outputs["div_one"]
    assert opt.outputs["mul_one"].op == "input"
    assert opt.outputs["div_two"].op == "multiply"
    assert opt.outputs["div_neg_q"].op == "multiply"
    # Non-power-of-two division must remain a divide to preserve exact IEEE rounding.
    assert opt.outputs["div_three"].op == "divide"

    # Bit-exact parity across normal, negative zero, and subnormal values.
    vals = np.array(
        [
            [0.0, -0.0, 1.0, -3.5, 1e-308, 5e-324],
            [1e300, -1e300, 1e-300, 2.2250738585072014e-308, 0.3, -0.7],
            [math.pi, -math.e, 1.0 / 3.0, -7.0 / 13.0, 1e150, -1e-150],
            [42.0, -42.0, 2.0**-100, -(2.0**100), 1e-320, -1e-320],
        ],
        dtype=np.float64,
    )
    ref = execute(prog, {"x": vals}).outputs
    got = execute(opt, {"x": vals}).outputs
    for key in prog.outputs:
        np.testing.assert_array_equal(got[key], ref[key])
        assert np.array_equal(np.signbit(got[key]), np.signbit(ref[key]))


def test_scalar_cpp_and_cuda_emit_rational_power_lowering_parity(
    tmp_path: Path,
) -> None:
    """Verify shared rational-power lowering eliminates pow() and matches IEEE pow."""
    x = input_tensor("x", TensorSpec((), role="input"))
    exponents = [
        Fraction(0, 1),
        Fraction(1, 1),
        Fraction(2, 1),
        Fraction(3, 1),
        Fraction(-1, 1),
        Fraction(-2, 1),
        Fraction(1, 2),
        Fraction(-1, 2),
        Fraction(3, 2),
        Fraction(-3, 2),
        Fraction(1, 3),
        Fraction(-1, 3),
        Fraction(2, 3),
        Fraction(4, 3),
        Fraction(-2, 3),
        Fraction(-5, 3),
        Fraction(1, 4),
        Fraction(3, 4),
        Fraction(-1, 4),
        Fraction(1, 6),
        Fraction(5, 6),
        Fraction(-5, 6),
    ]
    outputs = {f"p_{k}": power(x, exp) for k, exp in enumerate(exponents)}
    prog = Program(outputs)

    # 1. Verify CUDA emission has zero ::pow( calls for all 22 rational exponents.
    cuda_plan = plan_cuda(
        prog, cuda_target_info("sm_80"), schedule=TensorSchedule(threads=32)
    )
    cuda_src = emit_cuda(cuda_plan)
    assert "::pow(" not in cuda_src
    assert "::rsqrt(" in cuda_src
    assert "::cbrt(" in cuda_src

    # Verify non-supported rational denominators cleanly fall back to ::pow(.
    fallback_prog = Program({"p_fifth": power(x, Fraction(1, 5))})
    fallback_src = emit_cuda(
        plan_cuda(
            fallback_prog,
            cuda_target_info("sm_80"),
            schedule=TensorSchedule(threads=32),
        )
    )
    assert "::pow(" in fallback_src

    # 2. Verify scalar C++ emission has zero std::pow( calls and compiles + passes parity.
    cpp_src = emit_scalar_cpp(
        prog,
        function_name="eval_rational_powers",
        output_order=[f"p_{k}" for k in range(len(exponents))],
    )
    assert "std::pow(" not in cpp_src
    assert "std::cbrt(" in cpp_src
    assert "std::sqrt(" in cpp_src

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")

    out_decls = ", ".join(f"o_{k}" for k in range(len(exponents)))
    exp_list = ", ".join(f"{float(e):.17g}" for e in exponents)
    harness = tmp_path / "rpow_test.cpp"
    harness.write_text(
        "#include <cmath>\n#include <cstdio>\n#include <initializer_list>\n"
        + cpp_src
        + f"""
int main() {{
  const double exps[{len(exponents)}] = {{{exp_list}}};
  // Domain guard must still reject non-positive inputs.
  for (double bad : {{0.0, -0.0, -1.5}}) {{
    double {out_decls};
    if (eval_rational_powers(bad, {out_decls})) return 1;
  }}
  // Parity across normal, small, and huge positive inputs (overflow-safe).
  for (double xv : {{1e-100, 1e-12, 0.37, 1.0, 2.5, 1e12, 1e100}}) {{
    double {out_decls};
    if (!eval_rational_powers(xv, {out_decls})) return 2;
    const double got[{len(exponents)}] = {{{out_decls}}};
    for (int k = 0; k < {len(exponents)}; ++k) {{
      const double ref = std::pow(xv, exps[k]);
      const double err = std::fabs(got[k] - ref) / (1e-300 + std::fabs(ref));
      // Note: at x = 1e+-100, std::pow(x, double(4)/3) suffers |ln(x)| * eps (~1.7e-14)
      // from rounding the exponent 4/3 to FP64, whereas x * cbrt(x) stays ~1 ULP exact.
      if (!(err < 5e-14)) {{
        std::fprintf(stderr, "mismatch x=%e exp=%g got=%.17e ref=%.17e err=%e\\n",
                     xv, exps[k], got[k], ref, err);
        return 3;
      }}
    }}
  }}
  return 0;
}}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "rpow_test"
    subprocess.run(
        [compiler, "-std=c++20", "-O2", str(harness), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_resident_emitters_rational_power_lowering(dtype: str) -> None:
    """Verify CPU/CUDA static and dynamic resident emitters lower rational powers."""
    s_n = IndexSpace("n", "atom", 4)
    i_n = Index("n", s_n)
    x = input_tensor("x", TensorSpec((i_n,), dtype=dtype, role="input"))
    exponents = [
        Fraction(-3, 2),
        Fraction(-1, 2),
        Fraction(1, 3),
        Fraction(4, 3),
        Fraction(3, 4),
        Fraction(5, 6),
    ]
    prog = Program({f"p_{k}": power(x, exp) for k, exp in enumerate(exponents)})
    plan = plan_cuda(
        prog, cuda_target_info("sm_80"), schedule=TensorSchedule(threads=32)
    )
    dyn_axes = {"x": {0: "N"}}

    cpu_static_src, _ = emit_cpu_resident_source(plan)
    assert "std::pow(" not in cpu_static_src
    assert "std::cbrt(" in cpu_static_src
    assert "std::sqrt(" in cpu_static_src

    cpu_dyn_src, _ = emit_cpu_resident_dynamic_source(
        plan, dynamic_axes=dyn_axes, symbol_order=("N",)
    )
    assert "std::pow(" not in cpu_dyn_src
    assert "std::cbrt(" in cpu_dyn_src
    assert "std::sqrt(" in cpu_dyn_src

    cuda_dyn_src, _ = emit_cuda_resident_dynamic_source(
        plan, dynamic_axes=dyn_axes, symbol_order=("N",)
    )
    pow_tok = "powf(" if dtype == "float32" else "pow("
    rsqrt_tok = "rsqrtf(" if dtype == "float32" else "rsqrt("
    cbrt_tok = "cbrtf(" if dtype == "float32" else "cbrt("
    assert pow_tok not in cuda_dyn_src
    assert rsqrt_tok in cuda_dyn_src
    assert cbrt_tok in cuda_dyn_src

    # Verify unsupported rational denominators cleanly fall back to pow/powf/std::pow.
    fb_plan = plan_cuda(
        Program({"p5": power(x, Fraction(1, 5))}),
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(threads=32),
    )
    fb_cpu_static, _ = emit_cpu_resident_source(fb_plan)
    fb_cpu_dyn, _ = emit_cpu_resident_dynamic_source(
        fb_plan, dynamic_axes=dyn_axes, symbol_order=("N",)
    )
    fb_cuda_dyn, _ = emit_cuda_resident_dynamic_source(
        fb_plan, dynamic_axes=dyn_axes, symbol_order=("N",)
    )
    assert "std::pow(" in fb_cpu_static
    assert "std::pow(" in fb_cpu_dyn
    assert pow_tok in fb_cuda_dyn


def test_webgpu_emitter_rational_power_lowering() -> None:
    """Verify WebGPU WGSL lowers q in {1, 2, 4} without safe_pow_f32 and falls back for q=3."""
    s_n = IndexSpace("n", "atom", 4)
    i_n = Index("n", s_n)
    x = input_tensor("x", TensorSpec((i_n,), dtype="float32", role="input"))
    exponents = [
        Fraction(-3, 2),
        Fraction(-1, 2),
        Fraction(2, 1),
        Fraction(-2, 1),
        Fraction(3, 4),
        Fraction(-1, 4),
    ]
    prog = Program({f"p_{k}": power(x, exp) for k, exp in enumerate(exponents)})
    plan = plan_cuda(
        prog, cuda_target_info("sm_80"), schedule=TensorSchedule(threads=32)
    )
    wgsl_src = emit_webgpu_dynamic_bundle(
        plan, dynamic_axes={"x": {0: "N"}}, symbol_order=("N",)
    ).wgsl_source
    # Exclude the helper definition `fn safe_pow_f32(` when asserting no call sites.
    assert wgsl_src.count("safe_pow_f32(") == 1
    assert "inverseSqrt(" in wgsl_src
    assert "sqrt(" in wgsl_src
    # Positive fractional uses max(x, 0.0); negative fractional uses max(x, 1.0e-30);
    # negative integer uses safe_div_f32 without 1.0e-30 clamping.
    assert "max(x, 0.0)" in wgsl_src
    assert "max(x, 1.0e-30)" in wgsl_src
    assert "safe_div_f32(1.0, x)" in wgsl_src

    fb_plan = plan_cuda(
        Program({"p3": power(x, Fraction(1, 3))}),
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(threads=32),
    )
    fb_wgsl = emit_webgpu_dynamic_bundle(
        fb_plan, dynamic_axes={"x": {0: "N"}}, symbol_order=("N",)
    ).wgsl_source
    assert fb_wgsl.count("safe_pow_f32(") >= 2


def test_coalesce_transpose_drops_unit_axes_and_unlocks_tiled_kernels() -> None:
    """Verify unit-axis dropping collapses transposes to copies and 2D/3D tiled kernels."""
    from generativeqc_compiler.tensor.cuda_emit import _tiled_transpose_info
    from generativeqc_compiler.tensor.transpose_lowering import coalesce_transpose

    # 4D transpose with unit axes collapses to 2D (32, 64) swap (1, 0).
    assert coalesce_transpose((32, 1, 64, 1), (3, 2, 1, 0)) == ((32, 64), (1, 0))
    # Intervening size-1 source axis between contiguous dims (32, 16) merges to 512.
    assert coalesce_transpose((4, 64, 32, 1, 16), (0, 4, 1, 2, 3)) == (
        (4, 64, 512),
        (0, 2, 1),
    )
    # Unit-axis-only permutation collapses to 1D contiguous copy.
    assert coalesce_transpose((4, 64, 1), (0, 2, 1)) == ((256,), (0,))
    assert coalesce_transpose((1, 1, 1), (2, 0, 1)) == ((1,), (0,))
    assert coalesce_transpose((4, 0, 8), (0, 2, 1)) == ((4, 0, 8), (0, 2, 1))

    # Materialized 4D CUDA transpose with unit axes now qualifies for 16x16 tiled SMEM.
    s_u1 = IndexSpace("u1", "spin", 1)
    s_u2 = IndexSpace("u2", "auxiliary", 1)
    s_m = IndexSpace("m", "occupied", 24)
    s_n = IndexSpace("n", "ao", 32)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("u1", s_u1), Index("m", s_m), Index("u2", s_u2), Index("n", s_n)),
            dtype="float64",
            role="input",
        ),
    )
    prog = Program({"y": transpose(x, (3, 2, 1, 0))})
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(threads=32),
    )
    t_idx = next(i for i, st in enumerate(plan.steps) if st.node.op == "transpose")
    assert _tiled_transpose_info(plan, t_idx) == (1, 32, 24)
    cuda_src = emit_cuda(plan)
    assert "__shared__ double tile_buf[16][17];" in cuda_src
    cpu_src, _ = emit_cpu_resident_source(plan)
    assert "tiled_transpose_2d<double>" in cpu_src


def test_optimize_preserves_unit_transpose_and_identity_structure_and_folds_not() -> (
    None
):
    """Verify unit-axis transpose and structured identity survive optimize, while double logical_not cancels."""
    from generativeqc_compiler.tensor import logical_not

    s_b = IndexSpace("b", "batch", 3)
    s_u = IndexSpace("u", "spin", 1)
    s_n = IndexSpace("n", "occupied", 5)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("b", s_b), Index("u", s_u), Index("n", s_n)),
            dtype="float64",
            role="input",
        ),
    )
    # Unit-axis transposes MUST stay `transpose` in backend-agnostic optimize()
    # because dynamic-shape backends trace with representative extent 1.
    prog = Program({"y": transpose(x, (0, 2, 1))})
    opt = optimize(prog)
    assert any(n.op == "transpose" for n in opt.live_nodes)
    arr = np.arange(15, dtype=np.float64).reshape(3, 1, 5)
    np.testing.assert_array_equal(
        execute(opt, {"x": arr}).outputs["y"], execute(prog, {"x": arr}).outputs["y"]
    )

    # Representative 1x1 `structure="identity"` constant expands to I_NxN at runtime
    # and must NOT be treated as a uniform scalar 1 by multiply/divide identities.
    s_id = IndexSpace("d", "ao", 1)
    i1 = Index("i1", s_id)
    i2 = Index("i2", s_id)
    eye_1x1 = constant(
        (Fraction(1),),
        TensorSpec((i1, i2), dtype="float64", role="constant"),
        structure="identity",
    )
    mat = input_tensor("m", TensorSpec((i1, i2), dtype="float64", role="input"))
    id_prog = Program({"out": multiply(mat, eye_1x1)})
    id_opt = optimize(id_prog)
    assert any(n.op == "multiply" for n in id_opt.live_nodes)

    # Double logical_not cancels cleanly.
    mask = input_tensor("m", TensorSpec((Index("n", s_n),), dtype="bool", role="input"))
    bprog = Program({"out": logical_not(logical_not(mask))})
    bopt = optimize(bprog)
    assert all(n.op != "logical_not" for n in bopt.live_nodes)
    m_arr = np.array([True, False, True, True, False], dtype=np.bool_)
    np.testing.assert_array_equal(
        execute(bopt, {"m": m_arr}).outputs["out"],
        execute(bprog, {"m": m_arr}).outputs["out"],
    )
