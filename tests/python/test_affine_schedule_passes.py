"""Unit and compiled execution tests for composable affine middle-end passes.

Verifies every generic pass in ``generativeqc_compiler.tensor.affine_passes``
both individually and composed together:
1. Exact CSE preserving AD primal ``program.definitions``.
2. Elementwise and contraction-epilogue fusion composing with matrix tiling,
   cooperative reductions, multi-RHS batching, and arena reuse.
3. Multi-RHS invariance partitioning and disjoint shared/per-lane arenas.
4. Target-parameterized shared-memory tiling (2D matrix products & AO adjoints).
5. Target-budget register/accumulator-group splitting for epilogues and tiles.
6. Liveness-based + cross-size symbolic arena reuse and race-free inplace_add.
7. PassManager diagnostics, determinism, and bisection (disabled_passes/stop_after).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.method.ks_cpks import build_ks_cpks_maps
from generativeqc_compiler.method.wb97mv_df_response import df_response_maps
from generativeqc_compiler.method.wb97mv_grid_response import grid_maps
from generativeqc_compiler.method.wb97mv_nuclear_grid import nuclear_grid_ao_adjoints
from generativeqc_compiler.tensor import (
    AFFINE_BASELINE_POLICY,
    AFFINE_SCHEDULE_PASSES,
    AFFINE_STANDARD_CUDA_POLICY,
    AFFINE_STANDARD_HOST_POLICY,
    AffineTargetConfig,
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    multiply,
    plan_affine_schedule,
    reduce_sum,
)
from generativeqc_compiler.tensor.cuda_affine import emit_affine_cuda, emit_affine_work
from generativeqc_compiler.tensor.host_affine import emit_affine_host

if TYPE_CHECKING:
    from pathlib import Path


def _make_rich_program() -> tuple[Program, dict[str, str]]:
    """Construct a multi-shape program exercising all 7 affine passes at once."""
    ao = IndexSpace("ao", "ao", 4)
    aux = IndexSpace("aux", "auxiliary", 3)
    pts = IndexSpace("point", "batch", 5)

    def idx(name: str, space: IndexSpace) -> Index:
        return Index(name, space)

    a = input_tensor("a", TensorSpec((idx("i", ao), idx("k", aux)), role="input"))
    b = input_tensor("b", TensorSpec((idx("k", aux), idx("j", ao)), role="input"))
    c = input_tensor("c", TensorSpec((idx("i", ao), idx("j", ao)), role="input"))
    r = input_tensor("r", TensorSpec((idx("i", ao), idx("j", ao)), role="input"))
    w = input_tensor("w", TensorSpec((idx("p", pts),), role="input"))
    phi = input_tensor("phi", TensorSpec((idx("p", pts), idx("i", ao)), role="input"))

    # Duplicate matrix products to trigger CSE.
    ab_1 = einsum("ik,kj->ij", a, b)
    ab_2 = einsum("ik,kj->ij", a, b)
    # Multi-shape chain (ao x aux -> ao x ao -> point x ao -> point) for cross-size arena reuse.
    shared_mat = add(ab_1, c, coefficients=(1, Fraction(1, 2)))
    shared_scaled = multiply(ab_2, shared_mat)
    # Lane-varying branch depending on right input `r`.
    rhs_prod = einsum("ij,jk->ik", shared_scaled, r)
    rhs_plus = add(rhs_prod, r, coefficients=(1, Fraction(-1, 3)))
    # Contraction epilogue with multiple same-extent reductions for register splitting.
    epilogue_terms = [
        einsum("p,pi,ij->pj", w, phi, rhs_plus, coefficient=Fraction(1, k + 1))
        for k in range(10)
    ]
    combined = epilogue_terms[0]
    for term in epilogue_terms[1:]:
        combined = add(combined, term)
    reduced = reduce_sum(combined, (1,))
    program = Program(
        {
            "shared_out": shared_scaled,
            "varying_panel": combined,
            "varying_vec": reduced,
        },
        definitions=(ab_1,),
    )
    return program, {"ao": "nao", "aux": "naux", "point": "points"}


def test_unified_passes_compose_without_mutual_exclusion_cliffs() -> None:
    """CSE, fusion, matrix tiling, cooperative reductions, multi-RHS, splitting, and arena reuse compose."""
    program, extents = _make_rich_program()
    plan = plan_affine_schedule(
        program,
        name="rich",
        extents=extents,
        backend="cuda",
        policy=AFFINE_STANDARD_CUDA_POLICY,
        right_inputs=("r",),
    )
    summary = plan.summary()

    assert summary["cse_nodes_removed"] >= 1
    assert summary["matrix_tiled_nodes"] >= 2
    assert summary["absorbed_nodes"] >= 19
    assert summary["batched"] is True
    assert summary["shared_arena_slots"] >= 1
    assert summary["varying_arena_slots"] >= 1
    assert summary["arena_slots_after"] < summary["arena_slots_before"]
    # 10 interleaved reductions split by the default 8-accumulator register budget into (8, 2).
    varying_panel = plan.program.outputs["varying_panel"]
    assert varying_panel in plan.epilogue_splits
    split = plan.epilogue_splits[varying_panel]
    assert split.accumulator_limit == 8
    assert split.total_interleaved_sums == 10
    assert split.chunk_counts_by_extent["shape.nao"] == (8, 2)
    assert len(plan.pass_records) == len(AFFINE_SCHEDULE_PASSES)
    # Deterministic identity across repeated planning runs.
    again = plan_affine_schedule(
        program,
        name="rich",
        extents=extents,
        backend="cuda",
        policy=AFFINE_STANDARD_CUDA_POLICY,
        right_inputs=("r",),
    )
    assert plan.identity == again.identity

    # Composing cooperative reductions with matrix tiling, fusion, multi-RHS, and arena reuse
    # also succeeds cleanly (formerly rejected by mutual-exclusion ValueError cliffs).
    coop_policy = replace(
        AFFINE_STANDARD_CUDA_POLICY,
        parallel_output_reduction=True,
        parallel_scalar_reduction=True,
    )
    coop_plan = plan_affine_schedule(
        program,
        name="rich",
        extents=extents,
        backend="cuda",
        policy=coop_policy,
        right_inputs=("r",),
    )
    coop_summary = coop_plan.summary()
    assert coop_summary["matrix_tiled_nodes"] >= 2
    assert coop_summary["cooperative_reduction_nodes"] >= 1
    assert coop_summary["absorbed_nodes"] >= 9

    # Emits complete CUDA source and matching work receipt cleanly.
    cuda_source = emit_affine_cuda(
        {"rich": program},
        namespace="test_rich",
        extents=extents,
        schedule=coop_policy,
        right_inputs={"rich": ("r",)},
    )
    work_source = emit_affine_work(
        {"rich": program},
        namespace="test_rich",
        extents=extents,
        schedule=coop_policy,
    )
    assert "workspace_rich_batch(" in cuda_source
    assert "_matrix(" in cuda_source
    assert "partials[128]" in cuda_source
    assert (
        "work_rich(Extents shape, std::size_t& terms, std::size_t& tiled)"
        in work_source
    )


def test_register_budget_target_controls_epilogue_and_ao_tile_splitting() -> None:
    """Lowering target register/accumulator budgets tightens loop and tile-group splits."""
    program, extents = _make_rich_program()
    tight_target = AffineTargetConfig(
        max_registers_per_thread=36,  # (36 - 24) // 4 == 3 accumulators
        base_registers_per_thread=24,
        registers_per_accumulator=4,
        max_accumulators_per_loop=8,
    )
    assert tight_target.effective_accumulator_limit == 3
    tight_policy = replace(AFFINE_STANDARD_CUDA_POLICY, target=tight_target)
    plan = plan_affine_schedule(
        program,
        name="tight",
        extents=extents,
        backend="cuda",
        policy=tight_policy,
        right_inputs=("r",),
    )
    varying_panel = plan.program.outputs["varying_panel"]
    split = plan.epilogue_splits[varying_panel]
    assert split.accumulator_limit == 3
    assert split.chunk_counts_by_extent["shape.nao"] == (3, 3, 3, 1)
    assert split.estimated_peak_registers <= tight_target.max_registers_per_thread

    # Check AO adjoint tile splitting under tighter bucket cap on real production adjoints.
    adjoints = nuclear_grid_ao_adjoints()
    tight_ao = replace(
        AFFINE_STANDARD_CUDA_POLICY,
        tiled_matrix_products=False,
        tiled_ao_adjoints=True,
        target=AffineTargetConfig(max_accumulators_per_tile_group=4),
    )
    default_ao = replace(
        AFFINE_STANDARD_CUDA_POLICY,
        tiled_matrix_products=False,
        tiled_ao_adjoints=True,
    )
    right = ("d_ao0", "d_ao1", "d_ao2", "d_ao3", "d_density")
    p_default = plan_affine_schedule(
        adjoints["feature_mixed"],
        name="feature_mixed",
        extents={"point": "points", "ao": "nao"},
        policy=default_ao,
        right_inputs=right,
        strict_ao_tiles=True,
    )
    p_tight = plan_affine_schedule(
        adjoints["feature_mixed"],
        name="feature_mixed",
        extents={"point": "points", "ao": "nao"},
        policy=tight_ao,
        right_inputs=right,
        strict_ao_tiles=True,
    )
    assert len(p_default.ao_tiles) == 4
    assert len(p_tight.ao_tiles) == 4
    assert len(p_tight.ao_tile_groups) >= len(p_default.ao_tile_groups)
    assert all(
        group.max_shared_bytes <= tight_ao.target.max_shared_bytes
        for group in p_tight.ao_tile_groups
    )


def test_cross_size_arena_reuse_strictly_reduces_slots_on_production_maps() -> None:
    """Cross-size coalescing + fusion reduce arena slots across KS CPKS, DF, and grid maps."""
    # KS CPKS physical_residual benefits from CSE + matrix tiling + fusion + cross-size arena reuse.
    cpks = build_ks_cpks_maps(occupation=2)
    cpks_ext = {
        "cpks_ao": "nao",
        "cpks_orbital": "nao",
        "cpks_occupied": "nocc",
        "cpks_virtual": "nvir",
    }
    base_plan = plan_affine_schedule(
        cpks["physical_residual"],
        name="physical_residual",
        extents=cpks_ext,
        policy=AFFINE_BASELINE_POLICY,
    )
    opt_plan = plan_affine_schedule(
        cpks["physical_residual"],
        name="physical_residual",
        extents=cpks_ext,
        policy=AFFINE_STANDARD_CUDA_POLICY,
    )
    assert opt_plan.cse_nodes_removed == 2
    assert len(opt_plan.matrix_tiles) == 4
    assert opt_plan.arena.slots_after_reuse < base_plan.arena.slots_after_reuse

    # Grid potential benefits from CSE + fusion + arena reuse (formerly forbidden together).
    grid_pot = grid_maps()["potential"]
    grid_policy = replace(
        AFFINE_STANDARD_CUDA_POLICY,
        tiled_matrix_products=False,
        parallel_output_reduction=True,
        parallel_scalar_reduction=True,
    )
    grid_plan = plan_affine_schedule(
        grid_pot,
        name="potential",
        extents={"point": "points", "ao": "nao"},
        policy=grid_policy,
    )
    # AD already elides redundant identity/unit-scale nodes upstream, so CSE
    # removes the remaining genuine duplicate subexpressions rather than a
    # hardcoded historical pre-elision count.
    assert grid_plan.cse_nodes_removed > 0
    assert grid_plan.arena.slots_after_reuse < grid_plan.arena.slots_before_reuse

    # DF response composes matrix tiling + fusion + cross-size reuse + inplace_add.
    df_resp = df_response_maps()["rks_response"]
    df_ext = {
        "orbital": "nao",
        "auxiliary": "naux",
        "spin": "spins",
        "symmetric_pair": "npair",
    }
    equal_only = replace(AFFINE_STANDARD_CUDA_POLICY, cross_size_arena_reuse=False)
    p_eq = plan_affine_schedule(
        df_resp, name="rks_response", extents=df_ext, policy=equal_only
    )
    p_cross = plan_affine_schedule(
        df_resp, name="rks_response", extents=df_ext, policy=AFFINE_STANDARD_CUDA_POLICY
    )
    assert len(p_cross.matrix_tiles) == 8
    assert len(p_cross.absorbed) > 0
    assert p_cross.arena.cross_size_merges > 0
    assert p_cross.arena.slots_after_reuse < p_eq.arena.slots_after_reuse


def test_pass_manager_bisection_controls() -> None:
    """disabled_passes and stop_after bisect individual middle-end stages cleanly."""
    program, extents = _make_rich_program()
    no_cse = plan_affine_schedule(
        program,
        name="rich",
        extents=extents,
        policy=AFFINE_STANDARD_CUDA_POLICY,
        disabled_passes=("cse_and_canonicalize",),
    )
    assert no_cse.cse_nodes_removed == 0
    assert [r.name for r in no_cse.pass_records] == list(AFFINE_SCHEDULE_PASSES[1:])

    prefix = plan_affine_schedule(
        program,
        name="rich",
        extents=extents,
        policy=AFFINE_STANDARD_CUDA_POLICY,
        stop_after="fusion_plan",
    )
    assert [r.name for r in prefix.pass_records] == list(AFFINE_SCHEDULE_PASSES[:5])
    assert prefix.arena.shared_slots == ()


def test_compiled_host_cuda_shim_parity_for_fused_cross_size_and_multi_rhs(
    tmp_path: Path,
) -> None:
    """Execute emitted baseline vs fully composed CUDA + host schedules on CPU shim."""
    compiler = shutil.which("c++")
    launcher = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not launcher:
        pytest.skip("C++ compiler and verified compiler cache are required")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)

    program, extents = _make_rich_program()
    # Emit CUDA baseline vs full composed policy (excluding block-coop & matrix tiles so
    # single-thread host shim executes every kernel directly, including multi-RHS batching!).
    cuda_base = emit_affine_cuda(
        {"rich": program},
        namespace="cuda_base",
        extents=extents,
        schedule=AFFINE_BASELINE_POLICY,
    )
    cuda_opt_policy = replace(
        AFFINE_STANDARD_CUDA_POLICY,
        tiled_matrix_products=False,
        target=AffineTargetConfig(max_accumulators_per_loop=3),
    )
    cuda_opt = emit_affine_cuda(
        {"rich": program},
        namespace="cuda_opt",
        extents=extents,
        schedule=cuda_opt_policy,
        right_inputs={"rich": ("r",)},
    )
    host_opt = emit_affine_host(
        {"rich": program},
        namespace="host_opt",
        extents=extents,
        schedule=AFFINE_STANDARD_HOST_POLICY,
    )

    def strip_cuda_launch(code: str) -> str:
        # Handle single-lane, multi-panel (blockIdx.x), and multi-RHS (blockIdx.y) launches.
        def repl(match: re.Match[str]) -> str:
            kernel, cfg, args = match.group(1), match.group(2), match.group(3)
            grid_expr = cfg.rsplit(",", 3)[0].strip()
            return (
                f"{{ const auto _gx = _grid_x({grid_expr}); const auto _gy = _grid_y({grid_expr}); "
                "gridDim.x = _gx; gridDim.y = _gy; "
                "for (unsigned _y = 0; _y < _gy; ++_y) "
                "for (unsigned _x = 0; _x < _gx; ++_x) "
                f"{{ blockIdx.x = _x; blockIdx.y = _y; {kernel}({args}); }} }}"
            )

        return re.sub(
            r"(\w+(?:<[^<>]+>)?)<<<(.*?)>>>\((.*?)\);", repl, code, flags=re.DOTALL
        )

    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cmath>\n#include <cstddef>\nusing std::isfinite;\n"
        "#define __global__\n#define __host__\n#define __device__\n"
        "struct dim3 { unsigned x, y, z; dim3(unsigned x_=1, unsigned y_=1, unsigned z_=1) : x(x_), y(y_), z(z_) {} };\n"
        "static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, blockDim{1, 1, 1}, gridDim{1, 1, 1};\n"
        "inline unsigned _grid_x(unsigned x) { return x; }\n"
        "inline unsigned _grid_x(dim3 g) { return g.x; }\n"
        "inline unsigned _grid_y(unsigned) { return 1; }\n"
        "inline unsigned _grid_y(dim3 g) { return g.y; }\n"
        "using cudaError_t = int; using cudaStream_t = void*;\n"
        "constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;\n"
        "inline int cudaGetLastError() { return 0; }\n"
        "inline int atomicAdd(int* p, int v) { int old = *p; *p += v; return old; }\n"
        "inline int atomicExch(int* p, int v) { int old = *p; *p = v; return old; }\n"
    )
    (tmp_path / "cuda_base.hpp").write_text(strip_cuda_launch(cuda_base))
    (tmp_path / "cuda_opt.hpp").write_text(strip_cuda_launch(cuda_opt))
    (tmp_path / "host_opt.hpp").write_text(host_opt)

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        '#include "cuda_base.hpp"\n#include "cuda_opt.hpp"\n#include "host_opt.hpp"\n'
        "#include <cmath>\n#include <iostream>\n#include <vector>\n"
        "int main() {\n"
        "  const std::size_t nao = 4, naux = 3, points = 5;\n"
        "  const unsigned rights = 3;\n"
        "  std::vector<double> a(nao * naux), b(naux * nao), c(nao * nao),\n"
        "      phi(points * nao), w(points), r(rights * nao * nao);\n"
        "  for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.1 * (i + 1) - 0.5;\n"
        "  for (std::size_t i = 0; i < b.size(); ++i) b[i] = -0.07 * (i + 2) + 0.3;\n"
        "  for (std::size_t i = 0; i < c.size(); ++i) c[i] = 0.05 * (i + 1);\n"
        "  for (std::size_t i = 0; i < phi.size(); ++i) phi[i] = 0.13 * (i + 1) - 0.7;\n"
        "  for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.25 * (i + 1);\n"
        "  for (std::size_t i = 0; i < r.size(); ++i) r[i] = 0.03 * (i + 1) - 0.4;\n"
        "  cuda_base::Extents sb{nao, naux, points};\n"
        "  cuda_opt::Extents so{nao, naux, points};\n"
        "  host_opt::Extents sh{nao, naux, points};\n"
        "  std::size_t base_bytes = 0, opt_single = 0, opt_batch = 0, host_bytes = 0;\n"
        "  if (cuda_base::workspace_rich(sb, base_bytes)) return 10;\n"
        "  if (cuda_opt::workspace_rich(so, opt_single)) return 11;\n"
        "  if (cuda_opt::workspace_rich_batch(so, rights, opt_batch)) return 12;\n"
        "  if (!host_opt::workspace_rich(sh, host_bytes)) return 13;\n"
        "  if (!(opt_single < base_bytes && opt_batch < rights * base_bytes)) return 14;\n"
        "  if (!(host_bytes < base_bytes)) return 15;\n"
        "  std::vector<double> ws_base(base_bytes / 8), ws_opt(opt_batch / 8), ws_host(host_bytes / 8);\n"
        "  std::vector<double> b_shared(nao * nao), b_panel(rights * points * nao), b_vec(rights * points);\n"
        "  for (unsigned lane = 0; lane < rights; ++lane) {\n"
        "    int status = 0;\n"
        "    if (cuda_base::launch_rich(sb, a.data(), b.data(), c.data(), phi.data(),\n"
        "        r.data() + lane * nao * nao, w.data(),\n"
        "        b_shared.data(), b_panel.data() + lane * points * nao, b_vec.data() + lane * points,\n"
        "        ws_base.data(), base_bytes, &status, nullptr) || status) return 20;\n"
        "  }\n"
        "  std::vector<double> o_shared(nao * nao), o_panel(rights * points * nao), o_vec(rights * points);\n"
        "  cuda_opt::RightBatch<6, 3> batch{rights, false, {{0, 0, 0, 0, nao * nao, 0}}, {{0, points * nao, points}}};\n"
        "  int status_opt = 0;\n"
        "  if (cuda_opt::launch_rich(so, a.data(), b.data(), c.data(), phi.data(), r.data(), w.data(),\n"
        "      o_shared.data(), o_panel.data(), o_vec.data(), ws_opt.data(), opt_batch, &status_opt, nullptr, batch) || status_opt) return 21;\n"
        "  // Verify shared_ready=true second wave produces identical results.\n"
        "  std::vector<double> o_panel2(rights * points * nao), o_vec2(rights * points);\n"
        "  batch.shared_ready = true;\n"
        "  int status_opt2 = 0;\n"
        "  if (cuda_opt::launch_rich(so, a.data(), b.data(), c.data(), phi.data(), r.data(), w.data(),\n"
        "      o_shared.data(), o_panel2.data(), o_vec2.data(), ws_opt.data(), opt_batch, &status_opt2, nullptr, batch) || status_opt2) return 22;\n"
        "  // Verify host_opt matches lane 0.\n"
        "  std::vector<double> h_shared(nao * nao), h_panel(points * nao), h_vec(points);\n"
        "  host_opt::Input hi[6] = {{a.data(), a.size()}, {b.data(), b.size()}, {c.data(), c.size()},\n"
        "                           {phi.data(), phi.size()}, {r.data(), nao * nao}, {w.data(), w.size()}};\n"
        "  host_opt::Output ho[3] = {{h_shared.data(), h_shared.size()}, {h_panel.data(), h_panel.size()}, {h_vec.data(), h_vec.size()}};\n"
        "  if (host_opt::evaluate_rich(sh, hi, ho, ws_host) != host_opt::Status::success) return 23;\n"
        "  for (std::size_t i = 0; i < b_shared.size(); ++i) {\n"
        "    if (std::abs(b_shared[i] - o_shared[i]) > 1e-13) return 30;\n"
        "    if (std::abs(b_shared[i] - h_shared[i]) > 1e-13) return 31;\n"
        "  }\n"
        "  for (std::size_t i = 0; i < b_panel.size(); ++i) {\n"
        "    if (std::abs(b_panel[i] - o_panel[i]) > 1e-13) return 32;\n"
        "    if (std::abs(b_panel[i] - o_panel2[i]) > 1e-13) return 33;\n"
        "  }\n"
        "  for (std::size_t i = 0; i < b_vec.size(); ++i) {\n"
        "    if (std::abs(b_vec[i] - o_vec[i]) > 1e-13) return 34;\n"
        "    if (std::abs(b_vec[i] - o_vec2[i]) > 1e-13) return 35;\n"
        "  }\n"
        "  for (std::size_t i = 0; i < h_panel.size(); ++i)\n"
        "    if (std::abs(b_panel[i] - h_panel[i]) > 1e-13) return 36;\n"
        "  for (std::size_t i = 0; i < h_vec.size(); ++i)\n"
        "    if (std::abs(b_vec[i] - h_vec[i]) > 1e-13) return 37;\n"
        "  std::cout << base_bytes << ' ' << opt_single << ' ' << opt_batch << ' ' << host_bytes << '\\n';\n"
        "  return 0;\n"
        "}\n"
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [
            launcher,
            compiler,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wno-unused-parameter",
            "-Werror",
            "-ffp-contract=off",
            "-I",
            str(tmp_path),
            str(driver),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=60,
    )
    res = subprocess.run(
        [str(exe)], check=True, capture_output=True, text=True, timeout=10
    )
    base_bytes, opt_single, opt_batch, host_bytes = map(int, res.stdout.strip().split())
    assert opt_single < base_bytes
    assert opt_batch < 3 * base_bytes
    assert host_bytes < base_bytes


def test_affine_register_split_uses_static_cuda_cost_and_target_factory() -> None:
    """AffineTargetConfig.for_cuda_target and StaticCudaCost clamp infeasible register pressure."""
    program, extents = _make_rich_program()
    sm120_target = AffineTargetConfig.for_cuda_target("sm_120")
    assert sm120_target.cuda_arch == "sm_120"
    assert sm120_target.to_payload()["cuda_arch"] == "sm_120"

    plan = plan_affine_schedule(
        program,
        name="rich_sm120",
        extents=extents,
        backend="cuda",
        policy=replace(AFFINE_STANDARD_CUDA_POLICY, target=sm120_target),
        right_inputs=("r",),
    )
    split = plan.epilogue_splits[plan.program.outputs["varying_panel"]]
    assert split.occupancy_upper_bound is not None
    assert 0.0 < split.occupancy_upper_bound <= 1.0
    assert split.limiting_resources

    # An overly generous synthetic register budget (> 255 regs/thread) is
    # automatically clamped by StaticCudaCost so resident blocks stay >= 1.
    extreme_target = AffineTargetConfig.for_cuda_target(
        "sm_120",
        max_registers_per_thread=400,
        max_accumulators_per_loop=16,
        registers_per_accumulator=24,
        base_registers_per_thread=64,
    )
    clamped = plan_affine_schedule(
        program,
        name="rich_clamped",
        extents=extents,
        backend="cuda",
        policy=replace(AFFINE_STANDARD_CUDA_POLICY, target=extreme_target),
        right_inputs=("r",),
    )
    clamped_split = clamped.epilogue_splits[clamped.program.outputs["varying_panel"]]
    assert clamped_split.estimated_peak_registers <= 255
    assert clamped_split.occupancy_upper_bound is not None
    assert clamped_split.occupancy_upper_bound > 0.0


def test_affine_for_cuda_target_preserves_custom_limits_and_epilogue_threads() -> None:
    """Custom CudaTargetInfo limits survive in cost/payload and epilogues use 128 threads."""
    from generativeqc_compiler.common.cuda_target import cuda_target_info

    program, extents = _make_rich_program()
    catalog_target = AffineTargetConfig.for_cuda_target("sm_120")
    custom_info = replace(cuda_target_info("sm_120"), registers_per_sm=32768)
    custom_target = AffineTargetConfig.for_cuda_target(custom_info)

    assert "cuda_target_limits" not in catalog_target.to_payload()
    assert custom_target.to_payload()["cuda_target_limits"]["registers_per_sm"] == 32768
    assert catalog_target.to_payload() != custom_target.to_payload()

    plan_catalog = plan_affine_schedule(
        program,
        name="rich_catalog",
        extents=extents,
        backend="cuda",
        policy=replace(AFFINE_STANDARD_CUDA_POLICY, target=catalog_target),
        right_inputs=("r",),
    )
    plan_custom = plan_affine_schedule(
        program,
        name="rich_custom",
        extents=extents,
        backend="cuda",
        policy=replace(AFFINE_STANDARD_CUDA_POLICY, target=custom_target),
        right_inputs=("r",),
    )
    occ_catalog = plan_catalog.epilogue_splits[
        plan_catalog.program.outputs["varying_panel"]
    ].occupancy_upper_bound
    occ_custom = plan_custom.epilogue_splits[
        plan_custom.program.outputs["varying_panel"]
    ].occupancy_upper_bound
    assert occ_catalog == pytest.approx(0.75)
    assert occ_custom == pytest.approx(1.0 / 3.0)

    # Raising cooperative_threads to 256 must not alter add-root epilogue occupancy,
    # because add-root epilogues still launch with 128 threads.
    coop256_target = AffineTargetConfig.for_cuda_target(
        "sm_120", cooperative_threads=256
    )
    plan_coop256 = plan_affine_schedule(
        program,
        name="rich_coop256",
        extents=extents,
        backend="cuda",
        policy=replace(AFFINE_STANDARD_CUDA_POLICY, target=coop256_target),
        right_inputs=("r",),
    )
    occ_coop256 = plan_coop256.epilogue_splits[
        plan_coop256.program.outputs["varying_panel"]
    ].occupancy_upper_bound
    assert occ_coop256 == pytest.approx(0.75)

    # Custom target limits too small to fit even one resident epilogue block
    # must fail closed when an epilogue split is selected, while baseline
    # policies with epilogue fusion disabled still produce a schedule.
    infeasible_target = AffineTargetConfig.for_cuda_target(
        replace(cuda_target_info("sm_120"), registers_per_sm=2048)
    )
    baseline_plan = plan_affine_schedule(
        program,
        name="rich_infeasible_baseline",
        extents=extents,
        backend="cuda",
        policy=replace(AFFINE_BASELINE_POLICY, target=infeasible_target),
    )
    assert baseline_plan.epilogue_splits == {}
    with pytest.raises(
        ValueError, match="cannot admit even one resident epilogue block"
    ):
        plan_affine_schedule(
            program,
            name="rich_infeasible",
            extents=extents,
            backend="cuda",
            policy=replace(AFFINE_STANDARD_CUDA_POLICY, target=infeasible_target),
            right_inputs=("r",),
        )
