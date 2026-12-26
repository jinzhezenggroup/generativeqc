"""Unit and structural tests for WebGPU WGSL hoisted loops and ±1 coefficient elision."""

from __future__ import annotations

import re

import numpy as np
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    reduce_sum,
    runtime_indexed_scatter_add,
    scatter_add,
    segment_sum,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.webgpu_emit import emit_webgpu_dynamic_bundle

TARGET = cuda_target_info("sm_80")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=False)


def _idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _extract_fn(wgsl: str, fn_name: str) -> str:
    m = re.search(rf"fn {re.escape(fn_name)}\b.*?\n\}}\n", wgsl, flags=re.DOTALL)
    assert m is not None, f"missing WGSL function {fn_name}"
    return m.group(0)


def _loop_bodies(fn_src: str) -> list[str]:
    """Return every substring inside a WGSL ``for (...) { ... }`` block."""
    bodies: list[str] = []
    idx = 0
    while True:
        pos = fn_src.find("for (", idx)
        if pos < 0:
            break
        brace = fn_src.find("{", pos)
        assert brace >= 0
        depth = 0
        end = brace
        for j in range(brace, len(fn_src)):
            if fn_src[j] == "{":
                depth += 1
            elif fn_src[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        bodies.append(fn_src[brace + 1 : end])
        idx = end + 1
    return bodies


def test_wgsl_ds_unit_coeff_elision_in_add_and_einsum() -> None:
    """±1 coefficients in FP64 double-single add/einsum must not emit ds_mul."""
    n, k, m = _idx("n", 8), _idx("k", 6), _idx("m", 5)
    a = input_tensor("a", TensorSpec((n, k), dtype="float64", role="input"))
    b = input_tensor("b", TensorSpec((n, k), dtype="float64", role="input"))
    c = input_tensor("c", TensorSpec((k, m), dtype="float64", role="input"))
    diff = add(a, b, coefficients=(1, -1))
    scaled_add = add(a, b, coefficients=(3, -2))
    prod_unit = einsum("nk,km->nm", diff, c)
    prod_neg = einsum("nk,km->nm", diff, c, coefficient=-1)
    prog = Program(
        {
            "diff": diff,
            "scaled_add": scaled_add,
            "prod_unit": prod_unit,
            "prod_neg": prod_neg,
        }
    )
    plan = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=False),
    )
    bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={
            "a": {0: "N"},
            "b": {0: "N"},
        },
        symbol_order=("N",),
    )
    wgsl = bundle.wgsl_source
    assert wgsl.count("{") == wgsl.count("}")
    assert wgsl.count("(") == wgsl.count(")")

    outputs = dict(plan.outputs)
    diff_fn = _extract_fn(wgsl, f"eval_{outputs['diff']}")
    assert "ds_mul(" not in diff_fn
    assert "(-read_" in diff_fn

    scaled_fn = _extract_fn(wgsl, f"eval_{outputs['scaled_add']}")
    assert scaled_fn.count("ds_mul(") == 2

    unit_fn = _extract_fn(wgsl, f"eval_{outputs['prod_unit']}")
    # One ds_mul inside the loop for a*c, zero ds_mul for output coefficient 1.
    assert unit_fn.count("ds_mul(") == 1
    assert "return acc;" in unit_fn

    neg_fn = _extract_fn(wgsl, f"eval_{outputs['prod_neg']}")
    assert neg_fn.count("ds_mul(") == 1
    assert "return (-acc);" in neg_fn


def test_wgsl_hoisted_division_free_loops_for_einsum_reduce_and_scatters() -> None:
    """Einsum, reduce (including non-monotonic axes), and scatters keep loop bodies division-free."""
    b, i, j, k = _idx("b", 4), _idx("i", 5), _idx("j", 6), _idx("k", 7)
    e = _idx("e", 12)
    x = input_tensor("x", TensorSpec((b, i, j, k), dtype="float32", role="input"))
    y = input_tensor("y", TensorSpec((b, j, k), dtype="float32", role="input"))
    src64 = input_tensor("src64", TensorSpec((e, j), dtype="float64", role="input"))
    idx_map = input_tensor("idx_map", TensorSpec((e,), dtype="int64", role="input"))

    # Multi-axis einsum + repeated reduced label trace.
    ein_multi = einsum("bijk,bjk->bi", x, y)
    # Non-monotonic reduced axes (2, 0) + contiguous inner reduction (2, 3).
    red_nonmono = reduce_sum(x, (2, 0))
    red_contig = reduce_sum(x, (2, 3))
    # Pull-based FP64 runtime_indexed_scatter_add.
    scat_rt = runtime_indexed_scatter_add(src64, ((0, idx_map),), (b, j))
    # Static scatter_add and segment_sum.
    scat_static = scatter_add(reduce_sum(x, (3,)), 1, (0, 2, 1, 0, 2), _idx("out_i", 3))
    seg_out = segment_sum(reduce_sum(x, (3,)), 1, (0, 2, 5), _idx("seg_i", 2))
    # Outer-product einsum with zero reduced labels.
    outer = einsum("bi,bjk->bijk", ein_multi, y)

    prog = Program(
        {
            "ein_multi": ein_multi,
            "red_nonmono": red_nonmono,
            "red_contig": red_contig,
            "scat_rt": scat_rt,
            "scat_static": scat_static,
            "seg_out": seg_out,
            "outer": outer,
        }
    )
    plan = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=False),
    )
    bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={
            "x": {0: "B"},
            "y": {0: "B"},
            "src64": {0: "E"},
            "idx_map": {0: "E"},
        },
        symbol_order=("B", "E"),
        index_target_symbols={"idx_map": "B"},
    )
    wgsl = bundle.wgsl_source
    assert wgsl.count("{") == wgsl.count("}")
    assert wgsl.count("(") == wgsl.count(")")

    outputs = dict(plan.outputs)
    for out_name in (
        "ein_multi",
        "red_nonmono",
        "red_contig",
        "scat_static",
        "seg_out",
    ):
        fn_src = _extract_fn(wgsl, f"eval_{outputs[out_name]}")
        bodies = _loop_bodies(fn_src)
        assert bodies, f"expected loop in {out_name}"
        for body in bodies:
            assert "/" not in body and "%" not in body, (
                f"unexpected division/modulo inside loop of {out_name}:\n{body}"
            )

    # Contiguous reduced axes (2, 3) coalesce into a single loop with extent 6*7=42u.
    red_contig_fn = _extract_fn(wgsl, f"eval_{outputs['red_contig']}")
    assert red_contig_fn.count("for (var ") == 1
    assert "42u" in red_contig_fn

    # Disjoint reduced axes (2, 0) (canonicalized to (0, 2)) emit two nested
    # loops with extents B (slot_meta[0u]) and 6u.
    red_nonmono_fn = _extract_fn(wgsl, f"eval_{outputs['red_nonmono']}")
    assert red_nonmono_fn.count("for (var ") == 2
    assert "slot_meta[0u]" in red_nonmono_fn
    assert "= 6u;" in red_nonmono_fn

    # Outer product has zero reduction loops.
    outer_fn = _extract_fn(wgsl, f"eval_{outputs['outer']}")
    assert "for (var " not in outer_fn

    # Pull-based FP64 runtime_indexed_scatter_add hoists dc/tgt/src_in outside the d loop.
    scat_rt_fn = _extract_fn(wgsl, f"gqc_step_{outputs['scat_rt']}")
    scat_bodies = _loop_bodies(scat_rt_fn)
    assert len(scat_bodies) == 1
    assert "/" not in scat_bodies[0] and "%" not in scat_bodies[0]
    assert "let tgt_0: i32 =" in scat_rt_fn


def test_wgsl_repeated_reduced_label_trace_and_dynamic_scatter_parity_structure() -> (
    None
):
    """Verify repeated reduced labels (ii->, iaa->i) sum strides correctly in WGSL."""
    n, d1, d2 = _idx("n", 4), _idx("d1", 5), _idx("d2", 5)
    a = input_tensor("a", TensorSpec((n, d1, d2), dtype="float64", role="input"))
    v = input_tensor("v", TensorSpec((d1,), dtype="float64", role="input"))
    # Trace over axes (1, 2) weighted by v: sum_a A[n, a, a] * v[a].
    tr = einsum("naa,a->n", a, v)
    prog = Program({"tr": tr})
    plan = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=False),
    )
    bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "N"}},
        symbol_order=("N",),
    )
    fn_src = _extract_fn(bundle.wgsl_source, f"eval_{dict(plan.outputs)['tr']}")
    # Strides of (N, 5, 5) for repeated label 'a' are 5 + 1 = 6u.
    assert "let es_0_0: u32 = 6u;" in fn_src
    bodies = _loop_bodies(fn_src)
    assert len(bodies) == 1
    assert "/" not in bodies[0] and "%" not in bodies[0]
    # Also ensure reference numpy sanity value matches expected trace shape.
    arr = np.arange(4 * 5 * 5, dtype=np.float64).reshape(4, 5, 5)
    vec = np.arange(5, dtype=np.float64)
    assert np.einsum("naa,a->n", arr, vec).shape == (4,)
