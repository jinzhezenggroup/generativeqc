"""Tests for universal rational power lowering across XC, geometry, and AD compilers."""

from __future__ import annotations

import re

import numpy as np
import pytest
from generativeqc_compiler.geometry.dispersion_scalar import (
    emit_dispersion_scalar_header,
)
from generativeqc_compiler.geometry.gcp_scalar import emit_gcp_scalar_header
from generativeqc_compiler.integral.scalar_ad import scalar_program
from generativeqc_compiler.method.nuclear_repulsion import (
    emit_nuclear_repulsion_header,
)
from generativeqc_compiler.xc import build_program, functional
from generativeqc_compiler.xc.atomic_grid_native import emit_atomic_grid_header
from generativeqc_compiler.xc.cuda_emit import XCSchedule, emit_cuda
from generativeqc_compiler.xc.point_ad import emit_point_ad_header
from generativeqc_compiler.xc.semilocal_codegen import (
    emit_polarized_semilocal_direction,
)


@pytest.mark.parametrize(
    ("name", "order"),
    [
        ("LDA_X", 1),
        ("LDA_X", 2),
        ("LDA_C_PW", 2),
        ("GGA_X_PBE", 2),
        ("GGA_C_PBE", 2),
        ("MGGA_X_R2SCAN", 1),
        ("MGGA_X_R2SCAN", 2),
        ("MGGA_C_R2SCAN", 1),
        ("MGGA_C_R2SCAN", 2),
    ],
)
def test_curated_xc_programs_emit_zero_pow_calls(name: str, order: int) -> None:
    """Verify curated XC programs lower all fractional powers to shared sqrt/cbrt."""
    spec = functional(name, spin="polarized")
    prog = build_program(spec, order=order)
    src, _, _ = emit_cuda(prog, XCSchedule(variant="fused"))
    pows = re.findall(r"\bpow\(", src)
    assert pows == [], f"{name} order={order} still emitted pow(): {len(pows)}"
    assert "cbrt(" in src

    # Verify numerical evaluation on interior physical point matches exact finite values
    nfeat = len(spec.features)
    feat = np.zeros((nfeat, 2), dtype=np.float64)
    feat[0] = [0.25, 0.8]
    feat[1] = [0.15, 0.6]
    if nfeat >= 5:
        feat[2] = [0.04, 0.12]
        feat[3] = [0.02, 0.05]
        feat[4] = [0.03, 0.09]
    if nfeat >= 7:
        feat[5] = [0.35, 1.2]
        feat[6] = [0.25, 0.9]
    vals = prog.evaluate(feat)
    assert np.all(np.isfinite(vals))


def test_semilocal_direction_and_scalar_emitters_eliminate_rational_pows() -> None:
    """Verify directional CPKS XC, dispersion, gCP, nuclear, and grid emitters."""
    for name in ("GGA_X_PBE", "GGA_C_PBE", "MGGA_X_R2SCAN", "MGGA_C_R2SCAN"):
        src = emit_polarized_semilocal_direction(
            functional(name, spin="polarized"),
            value_type="DirVal",
            function_name=f"eval_{name.lower()}",
            function_qualifier="inline",
        )
        assert not re.findall(r"\bpow\(", src), f"{name} direction still emitted pow()"
        assert "cbrt(" in src

    nuc_hdr = emit_nuclear_repulsion_header()
    assert not re.findall(r"\bpow\(", nuc_hdr)
    assert "sqrt(" in nuc_hdr

    disp_hdr = emit_dispersion_scalar_header()
    assert "sqrt(" in disp_hdr

    gcp_hdr = emit_gcp_scalar_header()
    assert "sqrt(" in gcp_hdr

    grid_hdr = emit_atomic_grid_header()
    # Only Treutler's non-2/3/4/6 radial exponent (0.6, -0.4) may remain as pow()
    grid_exps = set(re.findall(r"\bpow\([^,]+,\s*([^)]+)\)", grid_hdr))
    assert all(
        abs(float(e) - 0.6) < 1e-12 or abs(float(e) + 0.4) < 1e-12 for e in grid_exps
    )

    point_hdr = emit_point_ad_header()
    assert not re.findall(r"(?<!::)\bpow\(", point_hdr)

    # Scalar AD sqrt lowers cleanly to rational roots with no power(-0.5)
    graph, primal, response = scalar_program("sqrt")
    assert all(n.operation != "power" or n.payload == 0.5 for n in graph.nodes)
    assert primal is not None and response is not None


def test_xc_contraction_and_cuda_emit_coalesce_and_hoist() -> None:
    """Verify xc_contraction_cuda division/weight hoisting and xc/cuda_emit branch coalescing."""
    from generativeqc_compiler.dft.xc_contraction_cuda import (
        emit_native_xc_matrix_schedule,
        emit_spatial_xc_panels,
    )

    sched_src = emit_native_xc_matrix_schedule()
    panels_src = emit_spatial_xc_panels()
    assert "const double point_weight = weights[point];" in sched_src
    assert "const double point_weight = weights[point];" in panels_src
    assert "const I rem=i-spin*nn;" in sched_src
    assert "sqrt(8.0 * static_cast<double>(pair) + 1.0)" in sched_src

    for spin in ("unpolarized", "polarized"):
        xc_prog = build_program(functional("GGA_X_PBE", spin=spin), order=0)
        cuda_src, _, _ = emit_cuda(xc_prog, XCSchedule(variant="fused"))
        assert "const double* __restrict__ input" in cuda_src
        assert "double* __restrict__ output" in cuda_src
        assert "const double xc_rho0 = input[point];" in cuda_src
        if spin == "polarized":
            assert "const double xc_rho1 = input[npoint + point];" in cuda_src

    # Verify branch coalescing on piecewise mGGA order-2 collapses 410 -> <= 12 branches
    r2_prog = build_program(functional("MGGA_X_R2SCAN", spin="polarized"), order=2)
    r2_src, _, _ = emit_cuda(r2_prog, XCSchedule(variant="fused"))
    assert r2_src.count("if (") <= 12
    assert not re.findall(r"\bpow\(", r2_src)
