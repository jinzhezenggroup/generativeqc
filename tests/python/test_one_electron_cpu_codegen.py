"""Regression gates for the #351 production CPU S/T/V Recurrence IR lowering."""

from __future__ import annotations

import ctypes as ct
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.integral.one_electron_cpu import (
    emit_one_electron_cpu,
    one_electron_cpu_inventory,
)
from generativeqc_compiler.integral.one_electron_recurrence import (
    build_one_electron_recurrence_module,
)
from generativeqc_compiler.integral.one_electron_values import (
    build_one_electron_component_kernel,
    build_one_electron_value_ir,
    evaluate_one_electron_primitive,
)
from generativeqc_compiler.integral.recurrence_ir import (
    CoulombRecurrence3D,
    prove_inplace_reverse_schedule,
)
from generativeqc_compiler.integral.shell_spec import cartesian_components

if TYPE_CHECKING:
    from pathlib import Path


def test_cpu_stv_inventory_is_shared_ir_and_bounded_to_spdf() -> None:
    inventory = one_electron_cpu_inventory()
    assert inventory["schema"] == "generativeqc.one_electron_cpu"
    assert inventory["version"] == 2
    assert inventory["precision"] == "fp64"
    assert inventory["maximum_angular"] == 3
    assert inventory["families"] == ["overlap", "kinetic", "nuclear_attraction"]
    assert len(inventory["values"]) == 48
    assert len(inventory["derivatives"]) == 48


def test_cpu_stv_emitter_is_deterministic_host_code() -> None:
    first = emit_one_electron_cpu()
    second = emit_one_electron_cpu()
    assert first == second
    assert "namespace generativeqc::integrals::generated_one_electron_cpu" in first
    assert "overlap_kinetic_gradient" in first
    assert "attraction(" in first
    assert "attraction_gradient" in first
    assert "boys_values<" in first
    assert "__device__" not in first
    assert "__forceinline__" not in first
    assert "__noinline__" not in first


def test_recurrence_ir_passes_prove_inplace_and_factor_shared_z() -> None:
    """Verify Recurrence IR passes derive table shapes, in-place Coulomb, and shared-z."""
    mod3 = build_one_electron_recurrence_module(max_angular=3)
    mod4 = build_one_electron_recurrence_module(max_angular=4)

    assert mod3.identity == build_one_electron_recurrence_module(max_angular=3).identity
    assert mod3.identity != mod4.identity
    assert mod3.pass_diagnostics["num_components"] == 20
    assert mod3.pass_diagnostics["s_table_shape"] == [5, 6]
    assert mod3.pass_diagnostics["e_table_shape"] == [5, 5, 9]
    assert mod3.pass_diagnostics["r_table_shape"] == [8, 8, 8]
    assert mod3.pass_diagnostics["coulomb_inplace"]["inplace_proven"] is True
    assert mod3.pass_diagnostics["coulomb_inplace"]["buffer_count"] == 1
    assert mod3.pass_diagnostics["attraction_gradient_contraction"] == {
        "input_contractions": 6,
        "factored_shared_z_groups": 1,
        "fused_outer_pairs": 2,
        "fused_3d_groups": 1,
    }
    # Higher angular momentum (g-shell) derives all bounds automatically.
    assert mod4.pass_diagnostics["num_components"] == 35
    assert mod4.pass_diagnostics["s_table_shape"] == [6, 7]
    assert mod4.pass_diagnostics["e_table_shape"] == [6, 6, 11]
    assert mod4.pass_diagnostics["r_table_shape"] == [10, 10, 10]
    assert mod4.pass_diagnostics["max_boys_order"] == 9

    # Reject non-negative dependency offsets that would cause WAR hazards in-place.
    with pytest.raises(ValueError, match="strictly negative"):
        prove_inplace_reverse_schedule(
            CoulombRecurrence3D(
                table_size=8,
                max_boys_order=7,
                dependency_offsets=((-1, 0, 0), (1, 0, 0)),
            )
        )


@pytest.mark.parametrize("max_angular", (3, 4))
def test_recurrence_ir_generated_stv_matches_symbolic_dag_oracle(
    tmp_path: Path, max_angular: int
) -> None:
    """Compile IR-generated S/T/V for s/p/d/f and g shells and verify vs symbolic DAG."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)

    header = tmp_path / f"one_electron_l{max_angular}.hpp"
    header.write_text(emit_one_electron_cpu(max_angular=max_angular))
    bridge = tmp_path / f"bridge_l{max_angular}.cpp"
    bridge.write_text(
        f'#include "{header.name}"\n'
        "namespace g = generativeqc::integrals::generated_one_electron_cpu;\n"
        'extern "C" __attribute__((visibility("default"))) void eval_stv(\n'
        "    double alpha, double beta,\n"
        "    double ax, double ay, double az,\n"
        "    double bx, double by, double bz,\n"
        "    double cx, double cy, double cz,\n"
        "    unsigned first, unsigned second,\n"
        "    double* out) {\n"
        "  const auto pair = g::make_pair(alpha, beta, ax, ay, az, bx, by, bz);\n"
        "  const auto st = g::overlap_kinetic(pair, first, second);\n"
        "  const auto stg = g::overlap_kinetic_gradient(pair, first, second);\n"
        "  const double v = g::attraction(pair, first, second, cx, cy, cz);\n"
        "  const auto vg = g::attraction_gradient(pair, first, second, cx, cy, cz);\n"
        "  out[0] = st.overlap; out[1] = st.kinetic; out[2] = v;\n"
        "  for (unsigned k = 0; k < 3; ++k) {\n"
        "    out[3 + k] = stg.first[k]; out[6 + k] = stg.second[k];\n"
        "    out[9 + k] = vg.first[k]; out[12 + k] = vg.second[k];\n"
        "  }\n"
        "}\n"
    )
    so_path = tmp_path / f"bridge_l{max_angular}.so"
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fvisibility=hidden",
            "-shared",
            "-fPIC",
            str(bridge),
            "-o",
            str(so_path),
        ],
        check=True,
        timeout=60,
    )
    lib = ct.CDLL(str(so_path))
    lib.eval_stv.argtypes = [ct.c_double] * 11 + [
        ct.c_uint,
        ct.c_uint,
        ct.POINTER(ct.c_double),
    ]

    alpha, beta = 0.73, 1.19
    a_pos = (0.2, -0.4, 0.8)
    b_pos = (-0.5, 0.6, -0.3)
    c_pos = (0.1, -0.2, 0.3)

    # Map (angular, label) -> flat component index.
    flat: list[tuple[int, str]] = [
        (l_ang, label)
        for l_ang in range(max_angular + 1)
        for label in cartesian_components(l_ang)
    ]

    def call_native(
        i: int,
        j: int,
        a: tuple[float, float, float] = a_pos,
        b: tuple[float, float, float] = b_pos,
    ) -> list[float]:
        buf = (ct.c_double * 15)()
        lib.eval_stv(alpha, beta, *a, *b, *c_pos, i, j, buf)
        return list(buf)

    # Sample representative pairs covering every angular shell including top shell (f or g).
    sample_indices = (
        [0, 1, 4, 5, 10, 14, 19] if max_angular == 3 else [0, 2, 7, 14, 20, 25, 34]
    )
    step = 1e-6
    for i in sample_indices:
        la, ca = flat[i]
        for j in sample_indices:
            lb, cb = flat[j]
            got = call_native(i, j)
            for slot, family in (
                (0, "overlap"),
                (1, "kinetic"),
                (2, "nuclear_attraction"),
            ):
                kernel = build_one_electron_component_kernel(
                    build_one_electron_value_ir(family, (la, lb)), (ca, cb)
                )
                centers = (
                    (a_pos, b_pos, c_pos)
                    if family == "nuclear_attraction"
                    else (a_pos, b_pos)
                )
                expected = evaluate_one_electron_primitive(
                    kernel, (alpha, beta), centers
                )
                assert got[slot] == pytest.approx(expected, rel=1e-12, abs=1e-13)
            # Independent finite-difference derivative check on A and B.
            for axis in range(3):
                a_p = tuple(a_pos[k] + (step if k == axis else 0.0) for k in range(3))
                a_m = tuple(a_pos[k] - (step if k == axis else 0.0) for k in range(3))
                b_p = tuple(b_pos[k] + (step if k == axis else 0.0) for k in range(3))
                b_m = tuple(b_pos[k] - (step if k == axis else 0.0) for k in range(3))
                vp_a = call_native(i, j, a=a_p)
                vm_a = call_native(i, j, a=a_m)
                vp_b = call_native(i, j, b=b_p)
                vm_b = call_native(i, j, b=b_m)
                fd_ds_a = (vp_a[0] - vm_a[0]) / (2 * step)
                fd_dt_a = (vp_a[1] - vm_a[1]) / (2 * step)
                fd_dv_a = (vp_a[2] - vm_a[2]) / (2 * step)
                fd_dv_b = (vp_b[2] - vm_b[2]) / (2 * step)
                assert got[3 + axis] == pytest.approx(fd_ds_a, rel=1e-7, abs=1e-9)
                assert got[6 + axis] == pytest.approx(fd_dt_a, rel=1e-7, abs=1e-9)
                assert got[9 + axis] == pytest.approx(fd_dv_a, rel=1e-7, abs=1e-9)
                assert got[12 + axis] == pytest.approx(fd_dv_b, rel=1e-7, abs=1e-9)
