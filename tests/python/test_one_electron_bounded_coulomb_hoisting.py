"""Executable parity and lowering tests for PR 22 integral Boys/reciprocal hoisting."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc_compiler.integral.blocks import RawBlock, TensorLayout
from generativeqc_compiler.integral.bounded_component import emit_bounded_component
from generativeqc_compiler.integral.contracted_coulomb import emit_quartet_jet
from generativeqc_compiler.integral.ir import (
    FOUR_CENTER_ERI_OPERATOR,
    build_integral_ir,
)
from generativeqc_compiler.integral.one_electron_cuda import (
    _emit_boys_support,
    emit_one_electron_values_cuda,
)
from generativeqc_compiler.integral.one_electron_derivatives import (
    build_one_electron_derivative_ir,
)
from generativeqc_compiler.integral.shell_signature import (
    BasisShell,
    CenterBinding,
    ShellSignature,
)

if TYPE_CHECKING:
    from pathlib import Path


def _reference_boys(max_order: int, t: float) -> list[float]:
    """Independent reference Boys values F_0(t)..F_max_order(t) in FP64."""
    if t == 0.0:
        return [1.0 / (2 * n + 1) for n in range(max_order + 1)]
    if t < 25.0:
        decay = math.exp(-t)
        term = 1.0 / (2 * max_order + 1)
        total = term
        for k in range(1, 512):
            term *= (2.0 * t) / (2 * max_order + 2 * k + 1)
            total += term
            if term <= total * 1e-18:
                break
        vals = [0.0] * (max_order + 1)
        vals[max_order] = decay * total
        for n in range(max_order, 0, -1):
            vals[n - 1] = (2.0 * t * vals[n] + decay) / (2 * n - 1)
        return vals
    root = math.sqrt(t)
    decay = math.exp(-t)
    vals = [0.5 * math.sqrt(math.pi / t) * math.erf(root)]
    for n in range(1, max_order + 1):
        vals.append(((2 * n - 1) * vals[-1] - decay) / (2.0 * t))
    return vals


def test_one_electron_boys_compiled_host_parity_and_cuda_arch_macro(
    tmp_path: Path,
) -> None:
    """Host C++ fixtures compiling with -D__CUDA_ARCH__ must still compile and match exact Boys."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")

    boys_src = _emit_boys_support(8)
    harness = (
        "#include <cmath>\n"
        "#define __device__\n"
        "#define __forceinline__ inline\n"
        + boys_src
        + """
extern "C" void eval_boys_0(double t, double* out) { boys_values<0>(t, out); }
extern "C" void eval_boys_4(double t, double* out) { boys_values<4>(t, out); }
extern "C" void eval_boys_8(double t, double* out) { boys_values<8>(t, out); }
"""
    )
    cpp = tmp_path / "boys_host.cpp"
    so = tmp_path / "boys_host.so"
    cpp.write_text(harness)
    # Explicitly pass -D__CUDA_ARCH__=1200 to mirror test_one_electron_values.py host fixtures.
    subprocess.check_call(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-D__CUDA_ARCH__=1200",
            "-shared",
            "-fPIC",
            str(cpp),
            "-o",
            str(so),
        ]
    )
    lib = ctypes.CDLL(str(so))
    for order in (0, 4, 8):
        fn = getattr(lib, f"eval_boys_{order}")
        fn.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        out = (ctypes.c_double * (order + 1))()
        for t in (
            0.0,
            1e-9,
            0.5,
            5.0,
            19.999,
            20.0,
            20.001,
            50.0,
            500.0,
            1e6,
            1e308,
            float(np.finfo(np.float64).max),
        ):
            fn(t, out)
            ref = _reference_boys(order, t)
            np.testing.assert_allclose(
                list(out),
                ref,
                rtol=2e-14,
                atol=1e-300,
                err_msg=f"order={order}, t={t}",
            )
        # Asymptotic +inf limit is 0.0 and NaN propagates cleanly.
        fn(math.inf, out)
        assert all(val == 0.0 for val in out)
        fn(math.nan, out)
        assert all(math.isnan(val) for val in out)


def test_one_electron_values_header_uses_cuda_rsqrt_and_hoisted_reciprocal() -> None:
    """Generated one-electron CUDA Boys uses CUDACC-guarded rsqrt and avoids per-order division."""
    source = emit_one_electron_values_cuda(4)
    assert "#if defined(__CUDACC__) && defined(__CUDA_ARCH__)" in source
    assert "rsqrt(argument)" in source
    assert "isfinite(argument)" in source
    assert "0.5 / argument" in source
    assert "/ (2.0 * argument)" not in source


def test_bounded_component_cpu_small_and_large_t_finite_diff_parity(
    tmp_path: Path,
) -> None:
    """Compiled bounded_component CPU kernels match finite differences in both Boys regimes."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")

    sig = ShellSignature(
        tuple(BasisShell(s, s, 2, convention="cartesian") for s in range(4)),
        tuple(CenterBinding(c) for c in range(4)),
    )
    layout = TensorLayout(
        ("center", "xyz", *sig.tensor_indices),
        (4, 3, *sig.component_shape),
    )
    eri_ir = build_integral_ir(
        sig,
        operator=FOUR_CENTER_ERI_OPERATOR,
        derivative=FOUR_CENTER_ERI_OPERATOR.nuclear_derivative(),
        contractions=(RawBlock(layout, layout.storage_bytes),),
    )
    nuc_ir = build_one_electron_derivative_ir("nuclear_attraction", (4, 4))

    cases = [
        (
            "eri_dddd",
            emit_bounded_component(eri_ir, ("xx", "yy", "zz", "xy"), backend="cpu"),
            16,
            13,
            4,
            [
                # small-t regime (t < boys_count + 16)
                [
                    0.8,
                    0.7,
                    0.9,
                    0.6,
                    0.0,
                    0.1,
                    -0.2,
                    0.3,
                    -0.1,
                    0.2,
                    1.0,
                    0.8,
                    0.5,
                    0.9,
                    1.1,
                    0.4,
                ],
                # zero-distance t == 0 edge case
                [
                    0.8,
                    0.7,
                    0.9,
                    0.6,
                    0.2,
                    -0.1,
                    0.3,
                    0.2,
                    -0.1,
                    0.3,
                    0.2,
                    -0.1,
                    0.3,
                    0.2,
                    -0.1,
                    0.3,
                ],
                # large-t regime (t >= boys_count + 16)
                [
                    1.5,
                    1.4,
                    1.6,
                    1.3,
                    0.0,
                    0.0,
                    0.0,
                    0.1,
                    0.2,
                    -0.1,
                    5.5,
                    4.2,
                    3.1,
                    5.4,
                    4.3,
                    3.0,
                ],
            ],
        ),
        (
            "nuc_gg",
            emit_bounded_component(nuc_ir, ("xxxx", "yyyy"), backend="cpu"),
            11,
            10,
            2,
            [
                [0.8, 0.7, 0.0, 0.1, -0.2, 0.3, -0.1, 0.2, 1.2, 0.8, 0.4],
                [1.5, 1.4, 0.0, 0.0, 0.0, 0.1, 0.2, -0.1, 4.5, 3.2, 2.8],
            ],
        ),
    ]

    step = 1e-6
    for name, src, n_in, n_out, exp_count, inputs_list in cases:
        # Verify exp(-t) is evaluated once and upward recurrence avoids per-order / (2.0 * t).
        assert src.count("exp(-t)") == 1
        assert "0.5 / t" in src
        assert "/ (2.0*t)" not in src
        cpp = tmp_path / f"{name}.cpp"
        so = tmp_path / f"{name}.so"
        cpp.write_text(src)
        subprocess.check_call(
            [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", str(cpp), "-o", str(so)]
        )
        lib = ctypes.CDLL(str(so))
        lib.evaluate.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]

        for raw in inputs_list:
            inp = np.asarray(raw, dtype=np.float64)
            out = np.zeros(n_out, dtype=np.float64)
            lib.evaluate(
                inp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert np.all(np.isfinite(out))
            # Translational invariance: sum of nuclear gradients over all centers vanishes.
            grad = out[1:].reshape(-1, 3)
            np.testing.assert_allclose(grad.sum(axis=0), 0.0, atol=1e-11)
            # Central finite-difference check on all coordinate derivatives.
            num = np.zeros(n_out - 1, dtype=np.float64)
            for coord in range(n_in - exp_count):
                plus = inp.copy()
                minus = inp.copy()
                plus[exp_count + coord] += step
                minus[exp_count + coord] -= step
                p_out = np.zeros(n_out, dtype=np.float64)
                m_out = np.zeros(n_out, dtype=np.float64)
                lib.evaluate(
                    plus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    p_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                lib.evaluate(
                    minus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    m_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                num[coord] = (p_out[0] - m_out[0]) / (2.0 * step)
            np.testing.assert_allclose(out[1:], num, rtol=2e-7, atol=1e-10)


def test_bounded_component_cuda_uses_rsqrt_and_hoisted_decay() -> None:
    """CUDA bounded_component emission hoists exp(-t) and uses guarded rsqrt(t) + hoisted reciprocal."""
    ir = build_one_electron_derivative_ir("nuclear_attraction", (4, 4))
    src = emit_bounded_component(ir, ("xxxx", "yyyy"), backend="cuda")
    assert src.count("exp(-t)") == 1
    assert "rsqrt(t)" in src
    assert "isfinite(t)" in src
    assert "0.5 / t" in src
    assert "/ (2.0*t)" not in src


@pytest.mark.parametrize(
    ("left", "right", "aux"),
    [(0, 0, 0), (2, 0, 0), (2, 2, 0), (1, 1, 1), (1, 0, 2)],
)
def test_contracted_coulomb_uses_rsqrt_and_reuse_reciprocal_boys(
    left: int, right: int, aux: int
) -> None:
    """Both KERNEL and HALF_CONTRACTION paths use rsqrt and boys_values<L, double, true>."""
    src = emit_quartet_jet(left, right, auxiliary_legs=aux)
    max_order = left + right + 2
    assert "rsqrt(bra[0] + ket[0])" in src
    assert f"boys_values<{max_order}, double, true>(" in src
    assert "sqrt(inverse)" not in src
