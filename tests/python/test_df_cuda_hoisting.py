"""Verify hoisted reciprocals and constant prefactors in DF and Direct Cartesian CUDA emitters."""

from __future__ import annotations

import re

from generativeqc_compiler.integral.df_cuda import emit_df_values_cuda
from generativeqc_compiler.integral.df_derivatives_cuda import (
    emit_df_boys_cuda,
    emit_df_geometry_cuda,
)
from generativeqc_compiler.integral.direct_cartesian_contraction_cuda import (
    emit_direct_cartesian_contraction_headers,
    emit_direct_cartesian_cpu_header,
)

_FP_DIV_OP = re.compile(r"(?<!/)/(?![/*])")


def test_df_values_rys_root_loop_is_division_free() -> None:
    source = emit_df_values_cuda()
    match = re.search(
        r"for\s*\(\s*unsigned\s+root\s*=\s*0;\s*root\s*<\s*Roots;", source
    )
    assert match is not None
    brace = source.index("{", match.end())
    depth = 0
    end = brace
    for idx in range(brace, len(source)):
        if source[idx] == "{":
            depth += 1
        elif source[idx] == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    body = source[brace + 1 : end]
    code_only = "\n".join(line.split("//", 1)[0] for line in body.splitlines())
    assert _FP_DIV_OP.search(code_only) is None, f"division in DF root loop:\n{body}"


def test_df_geometry_and_boys_hoist_reciprocals() -> None:
    for compensated in (False, True):
        geom = emit_df_geometry_cuda(compensated=compensated)
        assert geom.count("/(p+q)") <= 1
        assert "-beta/p" not in geom
        assert "alpha/p" not in geom
        assert "/(p*q*sqrt(p+q))" not in geom
    boys = emit_df_boys_cuda(compensated=False)
    assert "/(2*argument)" not in boys
    assert "erf(sqrt(argument))/sqrt(argument)" not in boys


def test_direct_cartesian_cuda_avoids_runtime_pow_kpi() -> None:
    headers = emit_direct_cartesian_contraction_headers()
    assert "pow(kPi, 2.5)" not in headers["generated_direct_cartesian.cuh"]
    assert "pow(kPi, 2.5)" not in emit_direct_cartesian_cpu_header()
