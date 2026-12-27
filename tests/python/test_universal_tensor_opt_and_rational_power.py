"""Tests for universal TensorIR view/algebraic passes and shared rational-power lowering."""

from __future__ import annotations

import math
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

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


def test_coalesce_symbolic_transpose_and_unified_gemm_axis_matcher() -> None:
    """Verify shared symbolic transpose coalescer and unified GEMM axis matching."""
    from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
        SymDim,
        _coalesce_sym_transpose,
    )
    from generativeqc_compiler.tensor.gemm_lowering import match_direct_gemm_axes
    from generativeqc_compiler.tensor.optimize import (
        _is_direct_gemm_layout_labels,
        _is_packed_gemm_labels,
    )
    from generativeqc_compiler.tensor.transpose_lowering import (
        coalesce_symbolic_transpose,
    )

    # 1. combine mode merges maximal contiguous source-axis runs.
    dims, perm = coalesce_symbolic_transpose(
        ("a", "c", "d", "b"), (0, 2, 3, 1), combine=lambda ds: "*".join(ds)
    )
    assert dims == ["a", "c*d", "b"]
    assert perm == [0, 2, 1]
    assert coalesce_symbolic_transpose((), (), combine=lambda ds: "*".join(ds)) == (
        [],
        [],
    )
    with pytest.raises(ValueError, match="exactly one"):
        coalesce_symbolic_transpose(("a",), (0,))
    with pytest.raises(ValueError, match="length"):
        coalesce_symbolic_transpose(("a", "b"), (0,), combine=lambda ds: "*".join(ds))

    # 2. try_merge mode respects non-linear SymDim merge boundaries.
    sym_dims, sym_perm = _coalesce_sym_transpose(
        (SymDim("N", 1), SymDim("E", 1), SymDim(None, 3)),
        (0, 1, 2),
    )
    # N and E cannot merge into a single linear SymDim, while E and 3 merge to 3*E.
    assert sym_dims == (SymDim("N", 1), SymDim("E", 3))
    assert sym_perm == (0, 1)

    # 3. optimize.py GEMM checks match gemm_lowering.match_direct_gemm_axes.
    # Direct NN/NT/TN/TT and swapped output N,M.
    assert _is_packed_gemm_labels(((0, 1, 2), (0, 2, 3)), (0, 1, 3))
    assert not _is_packed_gemm_labels(((0, 1, 2), (0, 2, 3)), (0, 3, 1))
    assert _is_direct_gemm_layout_labels(((0, 1, 2), (0, 2, 3)), (0, 3, 1))
    # Intra-group consistent M/K permutations match both gemm_lowering and optimize.
    assert _is_direct_gemm_layout_labels(((2, 1, 4, 3), (4, 3, 5)), (2, 1, 5))
    assert (
        match_direct_gemm_axes(
            (2, 1, 4, 3),
            (4, 3, 5),
            (2, 1, 5),
            (),
            (1, 2),
            (5,),
            (3, 4),
            allow_swap=True,
        )
        is not None
    )
    # Singleton extent stripping matches direct GEMM.
    assert _is_direct_gemm_layout_labels(
        ((0, 9, 1), (1, 2)), (0, 2, 9), extents={0: 4, 1: 8, 2: 6, 9: 1}
    )


def test_unified_arena_packers_for_cpu_static_and_smem() -> None:
    """Verify cpu.py, cpu_resident_dynamic_emit, and cuda_resident_dynamic_emit use strip packing cleanly."""
    from dataclasses import dataclass
    from types import SimpleNamespace

    from generativeqc_compiler.tensor.cpu import _plan_arena_slots
    from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
        SymDim,
        _pack_static_arena,
    )
    from generativeqc_compiler.tensor.cuda_resident_dynamic_emit import (
        _pack_smem_intervals,
    )

    @dataclass(frozen=True)
    class _FakeSpec:
        size: int
        itemsize: int

    @dataclass(frozen=True, eq=False)
    class _FakeNode:
        op: str
        name: str
        spec: _FakeSpec
        inputs: tuple[_FakeNode, ...] = ()
        attrs: tuple[tuple[str, object], ...] = ()

    # Construct a classic fragmentation workload where chronological first-fit
    # leaves a hole (peak 7) while offline 2D strip packing hits the exact
    # theoretical peak live optimum (5):
    # A(size=2, [0, 1]), B(size=1, [1, 2]), C(size=4, [2, 3]), D(size=1, [3, 4]).
    n_a = _FakeNode("add", "a", _FakeSpec(2, 8))
    n_b = _FakeNode("add", "b", _FakeSpec(1, 8), (n_a,))
    n_c = _FakeNode("add", "c", _FakeSpec(4, 8), (n_b,))
    n_d = _FakeNode("add", "d", _FakeSpec(1, 8), (n_c,))
    offsets, peak = _plan_arena_slots(
        [n_a, n_b, n_c, n_d],
        [n_d],
        alias_of={},
        fused_groups={},
        absorbed=frozenset(),
        typed=False,
    )
    assert peak == 5
    # Verify zero overlap between simultaneously live intervals.
    intervals_cpu = [
        (offsets[n_a], offsets[n_a] + 2, 0, 1),
        (offsets[n_b], offsets[n_b] + 1, 1, 2),
        (offsets[n_c], offsets[n_c] + 4, 2, 3),
        (offsets[n_d], offsets[n_d] + 1, 3, 4),
    ]
    for i, (s1, e1, f1, l1) in enumerate(intervals_cpu):
        for s2, e2, f2, l2 in intervals_cpu[i + 1 :]:
            if not (l1 < f2 or l2 < f1):
                assert e1 <= s2 or e2 <= s1

    # Verify _pack_static_arena preserves pinned prefix and strip-packs reusable steps.
    p_in = SimpleNamespace(
        op="input",
        inputs=(),
        spec=SimpleNamespace(size=4, itemsize=4),
        attrs={},
    )
    s_a = SimpleNamespace(
        op="add", inputs=(), spec=SimpleNamespace(size=8, itemsize=4), attrs={}
    )
    s_b = SimpleNamespace(
        op="add", inputs=(), spec=SimpleNamespace(size=4, itemsize=4), attrs={}
    )
    s_c = SimpleNamespace(
        op="add", inputs=(), spec=SimpleNamespace(size=16, itemsize=4), attrs={}
    )
    fake_plan = SimpleNamespace(
        steps=[
            SimpleNamespace(node=p_in, virtual=False, inputs=(), last_use=3),
            SimpleNamespace(node=s_a, virtual=False, inputs=(0,), last_use=2),
            SimpleNamespace(node=s_b, virtual=False, inputs=(1,), last_use=3),
            SimpleNamespace(node=s_c, virtual=False, inputs=(2,), last_use=3),
        ]
    )
    step_offs, table_offs, total_bytes = _pack_static_arena(
        fake_plan, [False, False, False, False], {}
    )
    assert table_offs == {}
    assert step_offs[0] == 0  # pinned input at offset 0 (16 bytes)
    # Peak live reusable bytes: max(32+16=48, 16+64=80); total = 16 + 80 = 96.
    assert total_bytes == 96
    assert all(step_offs[k] >= 16 for k in (1, 2, 3))

    # Verify _pack_smem_intervals packs tightly to 4-float alignment without overlap
    # and eliminates first-fit fragmentation (16+8+32=56 -> exact peak 8+32=40).
    smem_a = SimpleNamespace(
        op="einsum", inputs=(), spec=SimpleNamespace(size=16, itemsize=4), attrs={}
    )
    smem_b = SimpleNamespace(
        op="einsum", inputs=(0,), spec=SimpleNamespace(size=8, itemsize=4), attrs={}
    )
    smem_c = SimpleNamespace(
        op="einsum", inputs=(1,), spec=SimpleNamespace(size=32, itemsize=4), attrs={}
    )
    smem_steps = [
        SimpleNamespace(node=smem_a, virtual=False, inputs=()),
        SimpleNamespace(node=smem_b, virtual=False, inputs=(0,)),
        SimpleNamespace(node=smem_c, virtual=False, inputs=(1,)),
    ]
    smem_plan = SimpleNamespace(steps=smem_steps)
    sym_shapes = [
        (SymDim("N", 1), SymDim(None, 16)),
        (SymDim("N", 1), SymDim(None, 8)),
        (SymDim("N", 1), SymDim(None, 32)),
    ]
    smem_offs, smem_peak, aliases, inlines = _pack_smem_intervals(
        [0, 1, 2], smem_plan, sym_shapes, external_outputs=frozenset()
    )
    assert not aliases and not inlines
    # Peak live floats: max(16+8=24, 8+32=40) -> strip packing hits exact 40!
    assert smem_peak == 40
    assert all(v % 4 == 0 for v in smem_offs.values())


def test_tensor_cpu_rational_power_standalone_and_fused_parity(
    tmp_path: Path,
) -> None:
    """Verify tensor/cpu.py unified rational-power lowering matches NumPy across q in {1,2,3,4,6} and fallback."""
    from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
    from generativeqc_compiler.tensor import add
    from generativeqc_compiler.tensor.cpu import NativeTensorProgram

    sp = IndexSpace("n", "orbital", 16)
    i = Index("i", sp)
    x = input_tensor("x", TensorSpec((i,), role="input"))
    y = input_tensor("y", TensorSpec((i,), role="input"))
    exps = (
        ("p53", Fraction(5, 3)),
        ("pm32", Fraction(-3, 2)),
        ("p74", Fraction(7, 4)),
        ("pm56", Fraction(-5, 6)),
        ("p25", Fraction(2, 5)),
    )
    outs = {}
    for name, exp in exps:
        outs[f"s_{name}"] = power(x, exp)
        outs[f"f_{name}"] = add(power(x, exp), y)
    compiled = NativeTensorProgram(
        Program(outs), compiler=CppCompilerAdapter(Path("c++")), cache=tmp_path
    )
    x_v = np.linspace(0.08, 6.4, 16, dtype=np.float64)
    y_v = np.linspace(-1.5, 2.5, 16, dtype=np.float64)
    got = compiled.execute({"x": x_v, "y": y_v})
    for name, exp in exps:
        ref = np.power(x_v, float(exp))
        np.testing.assert_allclose(got[f"s_{name}"], ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got[f"f_{name}"], ref + y_v, rtol=1e-13, atol=1e-13)
    # Non-positive base must still fail closed.
    x_bad = x_v.copy()
    x_bad[3] = 0.0
    with pytest.raises((ValueError, RuntimeError)):
        compiled.execute({"x": x_bad, "y": y_v})


def test_native_dynamic_cuda_specialized_broadcast_emission() -> None:
    """Verify scalar, leading-contiguous, and trailing-contiguous dynamic CUDA broadcasts."""
    from generativeqc_compiler.tensor import broadcast
    from generativeqc_compiler.tensor.native_dynamic_cuda import emit_cuda_kernel

    sm = IndexSpace("o", "occupied", 4)
    sn = IndexSpace("v", "virtual", 5)
    sk = IndexSpace("q", "batch", 6)
    i, j, k = Index("i", sm), Index("j", sn), Index("k", sk)
    s0 = input_tensor("s0", TensorSpec((), role="input"))
    v_lead = input_tensor("v_lead", TensorSpec((i,), role="input"))
    v_trail = input_tensor("v_trail", TensorSpec((k,), role="input"))
    v_mid = input_tensor("v_mid", TensorSpec((j,), role="input"))
    dims = ("o", "v", "q")
    src_scalar = emit_cuda_kernel(
        broadcast(s0, (i, j, k), ()), 0, "k_scalar", {}, dimension_names=dims
    )
    src_lead = emit_cuda_kernel(
        broadcast(v_lead, (i, j, k), (0,)), 1, "k_lead", {}, dimension_names=dims
    )
    src_trail = emit_cuda_kernel(
        broadcast(v_trail, (i, j, k), (2,)), 2, "k_trail", {}, dimension_names=dims
    )
    src_mid = emit_cuda_kernel(
        broadcast(v_mid, (i, j, k), (1,)), 3, "k_mid", {}, dimension_names=dims
    )
    assert "const double bcast_v=generativeqc_tensor::finite(a0[0]" in src_scalar
    assert "a0[static_cast<unsigned int>(flat)/inner32]" in src_lead
    assert "a0[flat/bcast_inner]" in src_lead
    assert "a0[static_cast<unsigned int>(flat)%inner32]" in src_trail
    assert "a0[flat%bcast_inner]" in src_trail
    assert "const std::size_t c1=(flat/q)%v;" in src_mid


def test_cpu_fused_inline_const_transpose_and_runtime_aot_edge_cases(
    tmp_path: Path,
) -> None:
    """Verify fused transpose(uniform_const) compiles under -Werror and runtime_aot k==0/overflow guards."""
    from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
    from generativeqc_compiler.tensor import add, einsum, transpose
    from generativeqc_compiler.tensor.cpu import NativeTensorProgram, emit_cpu
    from generativeqc_compiler.tensor.runtime_aot import (
        RuntimeAotFunction,
        RuntimeShapeSpec,
        emit_runtime_aot_cpu,
        prepare_runtime_program,
    )

    # 1. Fused transpose(uniform_const) in tensor/cpu.py emits no unused stride var and matches NumPy.
    s0 = IndexSpace("s0", "orbital", 2)
    s1 = IndexSpace("s1", "orbital", 3)
    s2 = IndexSpace("s2", "orbital", 4)
    a0, a1, a2 = Index("a0", s0), Index("a1", s1), Index("a2", s2)
    x = input_tensor("x", TensorSpec((a1, a0, a2), role="input"))
    c_u = constant(
        (Fraction(3, 2),) * (2 * 3 * 4),
        TensorSpec((a0, a1, a2), role="constant"),
    )
    prog_tc = Program({"out": add(x, transpose(c_u, (1, 0, 2)))})
    cpu_src, _ = emit_cpu(prog_tc)
    assert "t_0_c" not in cpu_src
    compiled = NativeTensorProgram(
        prog_tc,
        compiler=CppCompilerAdapter(Path("c++")),
        cache=tmp_path,
    )
    xv = np.arange(24, dtype=np.float64).reshape(3, 2, 4)
    np.testing.assert_allclose(compiled.execute({"x": xv})["out"], xv + 1.5)

    # 2. Overflowing Fraction product in runtime_aot GEMM-add accumulation falls back cleanly.
    sm = IndexSpace("m", "orbital", 2)
    sn = IndexSpace("n", "orbital", 3)
    sk = IndexSpace("k", "orbital", 2)
    im, in_, ik = Index("im", sm), Index("in", sn), Index("ik", sk)
    ma = input_tensor("a", TensorSpec((im, ik), role="input"))
    mb = input_tensor("b", TensorSpec((ik, in_), role="input"))
    mx = input_tensor("x", TensorSpec((in_, im), role="input"))
    huge = Fraction(10**200, 1)
    g_huge = einsum("mk,kn->mn", ma, mb, coefficient=huge)
    prog_ovf = Program(
        {"out": add(g_huge, transpose(mx, (1, 0)), coefficients=(huge, 1))}
    )
    spec = RuntimeShapeSpec(
        dimensions=("m", "n", "k"),
        dimension_for_index=lambda idx: idx.space.name,
    )
    hdr_ovf = emit_runtime_aot_cpu(
        (RuntimeAotFunction("ovf", prepare_runtime_program(prog_ovf, backend="cpu")),),
        spec,
        namespace="ovf_ns",
    )
    assert "run_ovf_cpu" in hdr_ovf

    # 3. k == 0 beta == 1.0 GEMM must still check std::isfinite(c[idx]) on structural seeds.
    g_k0 = einsum("mk,kn->mn", ma, mb)
    prog_k0 = Program({"out": add(transpose(mx, (1, 0)), g_k0)})
    hdr_k0 = emit_runtime_aot_cpu(
        (RuntimeAotFunction("k0f", prepare_runtime_program(prog_k0, backend="cpu")),),
        spec,
        namespace="k0f_ns",
    )
    assert "if (beta == 1.0) return;" not in hdr_k0
    assert "if (beta != 1.0) c[idx] *= beta;" in hdr_k0


def test_cuda_stage_slice_handles_view_aliases_and_gemm_beta_accum() -> None:
    """Sharded CUDA stage-slice lowering must resolve view aliases and GEMM beta-accum."""
    from generativeqc_compiler.tensor import add, einsum, reshape, transpose
    from generativeqc_compiler.tensor.runtime_aot import (
        RuntimeShapeSpec,
        _emit_cuda_stage_slice,
        _plan_runtime_program,
        prepare_runtime_program,
    )

    sm = IndexSpace("m", "orbital", 2)
    sn = IndexSpace("n", "orbital", 3)
    sk = IndexSpace("k", "orbital", 2)
    sflat = IndexSpace("flat", "orbital", 4)
    im, in_, ik, iflat = (
        Index("im", sm),
        Index("in", sn),
        Index("ik", sk),
        Index("iflat", sflat),
    )
    ma_flat = input_tensor("a_flat", TensorSpec((iflat,), role="input"))
    ma = reshape(ma_flat, (im, ik))
    mb = input_tensor("b", TensorSpec((ik, in_), role="input"))
    mx = input_tensor("x", TensorSpec((in_, im), role="input"))
    out = add(transpose(mx, (1, 0)), einsum("mk,kn->mn", ma, mb))
    prog = prepare_runtime_program(Program({"out": out}), backend="cuda")
    spec = RuntimeShapeSpec(
        dimensions=("m", "n", "k"),
        derived=(("flat", "m * k"),),
        dimension_for_index=lambda idx: idx.space.name,
    )
    plan = _plan_runtime_program(prog, spec, fuse_elementwise=True)
    assert plan.view_aliases, "expected reshape view alias"
    assert plan.gemm_overrides, "expected GEMM beta-accumulation override"
    mid = len(plan.nodes) // 2
    kernels0: list[str] = []
    kernels1: list[str] = []
    s0, names0 = _emit_cuda_stage_slice(plan, "split_fn", spec, kernels0, 0, mid)
    s1, names1 = _emit_cuda_stage_slice(
        plan, "split_fn", spec, kernels1, mid, len(plan.nodes)
    )
    combined = "\n".join(s0 + s1)
    assert "AOT CUDA reshape mismatch" in combined
    assert names0[prog.outputs["out"]] == names1[prog.outputs["out"]]
