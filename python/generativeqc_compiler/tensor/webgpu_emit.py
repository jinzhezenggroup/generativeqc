"""Dynamic-extent WebGPU 1.0 WGSL AOT emitter for planned TensorIR programs.

Compiles a dynamic-extent :class:`TensorPlan` (such as an Array-API traced MLIP
energy + reverse-mode AD forces graph) into:

- ``kernels.wgsl``: Portable WebGPU 1.0 WGSL compute kernels strictly obeying
  the baseline WebGPU 1.0 limits (exactly 3 storage buffers per shader stage
  <= 8, <= 4 KiB workgroup storage <= 16 KiB, 2D workgroup grids for > 65535
  workgroups, and zero non-core WGSL extensions).
- ``webgpu_plan.json``: Compact execution plan describing:
  - immutable ``weights_arena`` copy descriptors referencing the *exact same*
    external ``weights.bin`` blob used by the CPU/WASM runtime (zero duplicated
    weight downloads);
  - mutable ``work_arena`` slot descriptors with symbolic linear extents and
    exact lifetime intervals for runtime first-fit GPU VRAM packing;
  - ordered dispatch schedule combining a single shared 32x32x16 tiled
    ``gqc_gemm_f32`` pipeline with per-step fused elementwise, reduction, and
    atomic scatter-add pipelines so an entire forward + backward evaluation
    runs in ONE ``device.queue.submit()`` with zero intermediate CPU readbacks.

Precision policy
----------------
WebGPU 1.0 lacks native ``f64`` storage buffers. ``float32`` tensors map 1:1 to
WGSL ``f32``; ``int64`` index tensors map to ``i32``; ``bool`` masks map to
``u32`` (0u/1u); and ``float64`` tensors (such as atomic reference energy bias
tables and total energy reduction) map to Dekker Double-Single ``vec2<f32>``
(~48-bit significand) using portable Knuth ``two_sum`` + Veltkamp ``two_prod``
so large total energies (~-20,000 eV) avoid FP32 summation cancellation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import typing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .cpu_resident_dynamic_emit import (
    DynamicAxisSpec,
    SymDim,
    _gemm_sym_dims,
    _sym_product,
    _sym_strides,
    _uniform_constant_value,
    propagate_symbolic_shapes,
)
from .cpu_resident_emit import _accumulation_dtype
from .cuda_plan import _index_table_values
from .ir import BINARY_TRANSCENDENTALS, COMPARISONS, TRANSCENDENTALS
from .rational_power import emit_rational_power_statements

WEBGPU_WGSL_MODULE_MARKER = "// === GQC_WGSL_MODULE:"

# Portable Dekker Double-Single (vec2<f32>) + safe math helpers shared by WGSL modules.
_WGSL_COMMON_HELPERS = """\
struct StepParams {
  u0: u32, u1: u32, u2: u32, u3: u32,
  u4: u32, u5: u32, u6: u32, u7: u32,
  u8: u32, u9: u32, u10: u32, u11: u32,
};

fn fp_barrier(x: f32, z: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(x) ^ z);
}

fn quick_two_sum(a: f32, b: f32, z: u32) -> vec2<f32> {
  let s: f32 = fp_barrier(a + b, z);
  let e: f32 = fp_barrier(b - fp_barrier(s - a, z), z);
  return vec2<f32>(s, e);
}

fn two_sum(a: f32, b: f32, z: u32) -> vec2<f32> {
  let s: f32 = fp_barrier(a + b, z);
  let v: f32 = fp_barrier(s - a, z);
  let e: f32 = fp_barrier(fp_barrier(a - fp_barrier(s - v, z), z) + fp_barrier(b - v, z), z);
  return vec2<f32>(s, e);
}

fn veltkamp_split(a: f32, z: u32) -> vec2<f32> {
  let c: f32 = fp_barrier(4097.0 * a, z);
  let a_big: f32 = fp_barrier(c - a, z);
  let a_hi: f32 = fp_barrier(c - a_big, z);
  let a_lo: f32 = fp_barrier(a - a_hi, z);
  return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32, z: u32) -> vec2<f32> {
  let p: f32 = fp_barrier(a * b, z);
  if (abs(a) > 1.0e18 || abs(b) > 1.0e18) {
    return vec2<f32>(p, 0.0);
  }
  let sa: vec2<f32> = veltkamp_split(a, z);
  let sb: vec2<f32> = veltkamp_split(b, z);
  let e0: f32 = fp_barrier(fp_barrier(sa.x * sb.x, z) - p, z);
  let e1: f32 = fp_barrier(e0 + fp_barrier(sa.x * sb.y, z), z);
  let e2: f32 = fp_barrier(e1 + fp_barrier(sa.y * sb.x, z), z);
  let err: f32 = fp_barrier(e2 + fp_barrier(sa.y * sb.y, z), z);
  return vec2<f32>(p, err);
}

fn ds_add(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  let s: vec2<f32> = two_sum(a.x, b.x, z);
  let t: vec2<f32> = two_sum(a.y, b.y, z);
  let c: f32 = fp_barrier(s.y + t.x, z);
  let v: vec2<f32> = quick_two_sum(s.x, c, z);
  return quick_two_sum(v.x, fp_barrier(t.y + v.y, z), z);
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  let p: vec2<f32> = two_prod(a.x, b.x, z);
  let c: f32 = fp_barrier(fp_barrier(a.x * b.y, z) + fp_barrier(a.y * b.x, z), z);
  return quick_two_sum(p.x, fp_barrier(p.y + c, z), z);
}

fn ds_div(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  let b_val: f32 = b.x + b.y;
  if (b_val == 0.0) { return vec2<f32>(0.0, 0.0); }
  let q1: f32 = a.x / b.x;
  let r: vec2<f32> = ds_add(a, -ds_mul(vec2<f32>(q1, 0.0), b, z), z);
  let q2: f32 = r.x / b.x;
  return quick_two_sum(q1, q2, z);
}

fn ds_cmp_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
  return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}

fn ds_cmp_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
  return (a.x > b.x) || (a.x == b.x && a.y > b.y);
}

fn ds_cmp_eq(a: vec2<f32>, b: vec2<f32>) -> bool {
  return a.x == b.x && a.y == b.y;
}

fn safe_div_f32(num: f32, den: f32) -> f32 {
  return select(num / den, 0.0, den == 0.0);
}

fn safe_tanh_f32(x: f32) -> f32 {
  return tanh(clamp(x, -20.0, 20.0));
}

fn safe_erf_f32(x: f32) -> f32 {
  let s: f32 = select(1.0, -1.0, x < 0.0);
  let ax: f32 = abs(x);
  let t: f32 = 1.0 / (1.0 + 0.3275911 * ax);
  let poly: f32 = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return s * (1.0 - poly * exp(-ax * ax));
}

fn safe_pow_f32(x: f32, e: f32) -> f32 {
  if (e == 0.0) { return 1.0; }
  if (e == 1.0) { return x; }
  if (e == 2.0) { return x * x; }
  if (e == 3.0) { return x * x * x; }
  if (e == -1.0) { return safe_div_f32(1.0, x); }
  if (e == 0.5) { return sqrt(max(x, 0.0)); }
  if (e == -0.5) { return inverseSqrt(max(x, 1.0e-30)); }
  return pow(max(x, 1.0e-30), e);
}

fn scaled_bilinear_f32(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> f32 {
  let den: f32 = e * f;
  if (den == 0.0) { return 0.0; }
  return (a * b - c * d) / den;
}
"""

# Shared 2x2 register-blocked 32x32x16 tiled FP32 GEMM kernel (3 storage bufs, 4 KiB shared).
_WGSL_SHARED_GEMM_F32 = """\
var<workgroup> gqc_sh_a: array<f32, 512>; // 32 x 16
var<workgroup> gqc_sh_b: array<f32, 512>; // 16 x 32

@compute @workgroup_size(16, 16, 1)
fn gqc_gemm_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let a_off: u32 = params.u0;
  let b_off: u32 = params.u1;
  let c_off: u32 = params.u2;
  let flags: u32 = params.u3;
  let batch_n: u32 = params.u4;
  let m: u32 = params.u5;
  let n: u32 = params.u6;
  let k: u32 = params.u7;
  let alpha: f32 = bitcast<f32>(params.u8);

  let b_idx: u32 = wg_id.z;
  if (b_idx >= batch_n) { return; }

  let trans_a: bool = (flags & 1u) != 0u;
  let trans_b: bool = (flags & 2u) != 0u;
  let a_is_w: bool = (flags & 4u) != 0u;
  let b_is_w: bool = (flags & 8u) != 0u;

  let a_base: u32 = a_off + b_idx * m * k;
  let b_base: u32 = b_off + b_idx * k * n;
  let c_base: u32 = c_off + b_idx * m * n;

  let tid: u32 = lid.y * 16u + lid.x;
  let row_base: u32 = wg_id.y * 32u;
  let col_base: u32 = wg_id.x * 32u;

  var acc00: f32 = 0.0;
  var acc01: f32 = 0.0;
  var acc10: f32 = 0.0;
  var acc11: f32 = 0.0;

  let num_k_tiles: u32 = (k + 15u) / 16u;
  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k0: u32 = kt * 16u;
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
      let lin: u32 = tid + s * 256u;
      let a_r: u32 = lin >> 4u;
      let a_k: u32 = lin & 15u;
      let gr: u32 = row_base + a_r;
      let gk: u32 = k0 + a_k;
      var va: f32 = 0.0;
      if (gr < m && gk < k) {
        let idx_a: u32 = a_base + select(gr * k + gk, gk * m + gr, trans_a);
        va = select(bitcast<f32>(work_arena[idx_a]), bitcast<f32>(weights_arena[idx_a]), a_is_w);
      }
      gqc_sh_a[lin] = va;

      let b_k: u32 = lin >> 5u;
      let b_c: u32 = lin & 31u;
      let gbk: u32 = k0 + b_k;
      let gbc: u32 = col_base + b_c;
      var vb: f32 = 0.0;
      if (gbk < k && gbc < n) {
        let idx_b: u32 = b_base + select(gbk * n + gbc, gbc * k + gbk, trans_b);
        vb = select(bitcast<f32>(work_arena[idx_b]), bitcast<f32>(weights_arena[idx_b]), b_is_w);
      }
      gqc_sh_b[lin] = vb;
    }
    workgroupBarrier();

    let lr0: u32 = lid.y * 2u;
    let lc0: u32 = lid.x * 2u;
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      let a0: f32 = gqc_sh_a[lr0 * 16u + kk];
      let a1: f32 = gqc_sh_a[(lr0 + 1u) * 16u + kk];
      let b0: f32 = gqc_sh_b[kk * 32u + lc0];
      let b1: f32 = gqc_sh_b[kk * 32u + lc0 + 1u];
      acc00 = fma(a0, b0, acc00);
      acc01 = fma(a0, b1, acc01);
      acc10 = fma(a1, b0, acc10);
      acc11 = fma(a1, b1, acc11);
    }
    workgroupBarrier();
  }

  let r0: u32 = row_base + lid.y * 2u;
  let c0: u32 = col_base + lid.x * 2u;
  if (r0 < m && c0 < n) {
    work_arena[c_base + r0 * n + c0] = bitcast<u32>(alpha * acc00);
  }
  if (r0 < m && c0 + 1u < n) {
    work_arena[c_base + r0 * n + c0 + 1u] = bitcast<u32>(alpha * acc01);
  }
  if (r0 + 1u < m && c0 < n) {
    work_arena[c_base + (r0 + 1u) * n + c0] = bitcast<u32>(alpha * acc10);
  }
  if (r0 + 1u < m && c0 + 1u < n) {
    work_arena[c_base + (r0 + 1u) * n + c0 + 1u] = bitcast<u32>(alpha * acc11);
  }
}
"""

_WGSL_ATOMIC_HELPERS = """\
fn atomic_add_f32(word_idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var old_bits: u32 = atomicLoad(&work_arena_atomic[word_idx]);
  loop {
    let next_bits: u32 = bitcast<u32>(bitcast<f32>(old_bits) + val);
    let res = atomicCompareExchangeWeak(&work_arena_atomic[word_idx], old_bits, next_bits);
    if (res.exchanged) { break; }
    old_bits = res.old_value;
  }
}

fn atomic_max_f32(word_idx: u32, val: f32) {
  var old_bits: u32 = atomicLoad(&work_arena_atomic[word_idx]);
  loop {
    let cur: f32 = bitcast<f32>(old_bits);
    if (!(val > cur)) { break; }
    let next_bits: u32 = bitcast<u32>(val);
    let res = atomicCompareExchangeWeak(&work_arena_atomic[word_idx], old_bits, next_bits);
    if (res.exchanged) { break; }
    old_bits = res.old_value;
  }
}
"""


@dataclass(frozen=True)
class WebGpuDynamicBundle:
    """Emitted WebGPU 1.0 WGSL shader source and runtime dispatch plan."""

    wgsl_source: str
    plan_json: dict[str, typing.Any]
    wgsl_sha256: str
    plan_sha256: str


def _wgsl_type(dtype: str) -> str:
    return {
        "float32": "f32",
        "float64": "vec2<f32>",
        "int64": "i32",
        "bool": "u32",
    }[dtype]


def _wgsl_words(dtype: str) -> int:
    return 2 if dtype == "float64" else 1


def _wgsl_zero(dtype: str) -> str:
    if dtype == "float32":
        return "0.0"
    if dtype == "float64":
        return "vec2<f32>(0.0, 0.0)"
    if dtype == "int64":
        return "0i"
    if dtype == "bool":
        return "0u"
    raise ValueError(f"unsupported WGSL dtype: {dtype}")


def _wgsl_f32_lit(val: float) -> str:
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"f32({s})"


def _wgsl_ds_lit(val: float) -> str:
    import numpy as np

    f_val = float(val)
    hi = float(np.float32(f_val))
    lo = float(np.float32(f_val - hi))
    return f"vec2<f32>({_wgsl_f32_lit(hi)}, {_wgsl_f32_lit(lo)})"


def _wgsl_literal(dtype: str, raw: typing.Any) -> str:
    if dtype == "bool":
        return "1u" if raw else "0u"
    if dtype == "int64":
        return f"i32({int(raw)})"
    if isinstance(raw, tuple) and len(raw) == 2:
        fval = float(Fraction(raw[0], raw[1]))
    else:
        fval = float(raw)
    if dtype == "float32":
        return _wgsl_f32_lit(fval)
    if dtype == "float64":
        return _wgsl_ds_lit(fval)
    raise ValueError(f"unsupported literal dtype: {dtype}")


def _wgsl_cast(expr: str, src_dtype: str, dst_dtype: str) -> str:
    if src_dtype == dst_dtype:
        return expr
    if dst_dtype == "float32":
        if src_dtype == "float64":
            return f"(({expr}).x + ({expr}).y)"
        return f"f32({expr})"
    if dst_dtype == "float64":
        if src_dtype == "float32":
            return f"vec2<f32>({expr}, 0.0)"
        return f"vec2<f32>(f32({expr}), 0.0)"
    if dst_dtype == "int64":
        if src_dtype == "float64":
            return f"i32(({expr}).x + ({expr}).y)"
        return f"i32({expr})"
    if dst_dtype == "bool":
        if src_dtype == "float64":
            return f"select(0u, 1u, (({expr}).x + ({expr}).y) != 0.0)"
        if src_dtype == "float32":
            return f"select(0u, 1u, ({expr}) != 0.0)"
        if src_dtype == "int64":
            return f"select(0u, 1u, ({expr}) != 0i)"
    raise ValueError(f"unsupported WGSL cast {src_dtype} -> {dst_dtype}")


def _sym_wgsl_expr(dim: SymDim, sym_ids: typing.Mapping[str, int]) -> str:
    if dim.sym is None:
        return f"{dim.factor}u"
    sid = sym_ids[dim.sym]
    if dim.factor == 1:
        return f"slot_meta[{sid}u]"
    return f"({dim.factor}u * slot_meta[{sid}u])"


def _coeff_unit_sign(raw: typing.Any) -> int | None:
    """Return +1 or -1 when a TensorIR rational/numeric coefficient is exact ±1."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, tuple) and len(raw) == 2:
        val = Fraction(raw[0], raw[1])
        return 1 if val == 1 else (-1 if val == -1 else None)
    if isinstance(raw, Fraction):
        return 1 if raw == 1 else (-1 if raw == -1 else None)
    if isinstance(raw, (int, float)):
        return 1 if raw == 1 else (-1 if raw == -1 else None)
    return None


def _hoist_wgsl_coords(
    prefix: str,
    linear: str,
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
) -> tuple[list[str], list[str]]:
    """Decode linear index into hoisted WGSL ``u32`` coordinate bindings once.

    Skips static unit axes (constant ``0u``) and uses incremental division/modulo
    from innermost to outermost axis so rank-R shapes pay at most ``R - 1``
    integer divisions total instead of re-dividing per operand or loop iteration.
    """
    rank = len(shape)
    if rank == 0:
        return [], []
    coords = ["0u"] * rank
    non_unit = [
        ax for ax, dim in enumerate(shape) if not (dim.is_static and dim.factor == 1)
    ]
    if not non_unit:
        return [], coords
    if len(non_unit) == 1:
        coords[non_unit[0]] = linear
        return [], coords
    stmts: list[str] = []
    rem = linear
    for ax in reversed(non_unit[1:]):
        ext = _sym_wgsl_expr(shape[ax], sym_ids)
        c_var = f"{prefix}_{ax}"
        r_var = f"{prefix}_rem_{ax}"
        stmts.append(f"  let {c_var}: u32 = ({rem}) % ({ext});")
        stmts.append(f"  let {r_var}: u32 = ({rem}) / ({ext});")
        coords[ax] = c_var
        rem = r_var
    coords[non_unit[0]] = rem
    return stmts, coords


def _sym_wgsl_stride_sum(
    strides_list: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
) -> str:
    """Return a WGSL ``u32`` expression for the sum of symbolic strides."""
    if not strides_list:
        return "0u"
    if len(strides_list) == 1:
        return _sym_wgsl_expr(strides_list[0], sym_ids)
    # Combine static strides and sum any symbolic terms cleanly.
    static_total = sum(d.factor for d in strides_list if d.is_static)
    sym_terms = [_sym_wgsl_expr(d, sym_ids) for d in strides_list if not d.is_static]
    if static_total:
        sym_terms.append(f"{static_total}u")
    return " + ".join(sym_terms) or "0u"


def _sym_wgsl_offset_terms(
    terms: typing.Sequence[tuple[str, SymDim]],
    sym_ids: typing.Mapping[str, int],
) -> str:
    """Build a WGSL ``u32`` linear offset from ``(coord_expr, stride)`` pairs."""
    parts: list[str] = []
    for coord, stride in terms:
        if coord == "0u" or (stride.is_static and stride.factor == 0):
            continue
        if stride.is_static and stride.factor == 1:
            parts.append(f"({coord})")
        else:
            parts.append(f"(({coord}) * ({_sym_wgsl_expr(stride, sym_ids)}))")
    return " + ".join(parts) or "0u"


def _sym_wgsl_coord(
    linear: str,
    shape: typing.Sequence[SymDim],
    axis: int,
    sym_ids: typing.Mapping[str, int],
) -> str:
    stride = _sym_product(shape[axis + 1 :])
    extent = shape[axis]
    if axis == 0:
        if stride.is_static and stride.factor == 1:
            return f"({linear})"
        return f"(({linear}) / ({_sym_wgsl_expr(stride, sym_ids)}))"
    ext_expr = _sym_wgsl_expr(extent, sym_ids)
    if stride.is_static and stride.factor == 1:
        return f"(({linear}) % ({ext_expr}))"
    return f"((({linear}) / ({_sym_wgsl_expr(stride, sym_ids)})) % ({ext_expr}))"


def _sym_wgsl_flat(
    coords: typing.Sequence[str],
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
) -> str:
    terms: list[str] = []
    for coord, stride in zip(coords, _sym_strides(shape), strict=True):
        if stride.is_static and stride.factor == 1:
            terms.append(f"({coord})")
        else:
            terms.append(f"(({coord}) * ({_sym_wgsl_expr(stride, sym_ids)}))")
    return " + ".join(terms) or "0u"


def _sym_dim_json(dim: SymDim, sym_ids: typing.Mapping[str, int]) -> dict[str, int]:
    return {
        "sym_id": -1 if dim.sym is None else sym_ids[dim.sym],
        "factor": int(dim.factor),
    }


def _emit_step_read_fn(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    n_syms: int,
    uniform_constants: typing.Mapping[int, typing.Any],
    weight_word_offsets: typing.Mapping[int, int],
    table_word_offsets: typing.Mapping[int, int],
    work_slot_id: typing.Mapping[int, int],
    atomic_mode: bool,
) -> str:
    step = plan.steps[step_idx]
    node = step.node
    dtype = node.spec.dtype
    ty = _wgsl_type(dtype)

    if step_idx in uniform_constants:
        lit = _wgsl_literal(dtype, uniform_constants[step_idx])
        return f"fn read_{step_idx}(z: u32) -> {ty} {{ return {lit}; }}\n"

    if not step.virtual:
        if step_idx in weight_word_offsets:
            w_off = weight_word_offsets[step_idx]
            if dtype == "float64":
                return (
                    f"fn read_{step_idx}(z: u32) -> vec2<f32> {{\n"
                    f"  let w: u32 = {w_off}u + z * 2u;\n"
                    "  return vec2<f32>(bitcast<f32>(weights_arena[w]), bitcast<f32>(weights_arena[w + 1u]));\n"
                    "}\n"
                )
            if dtype == "float32":
                return f"fn read_{step_idx}(z: u32) -> f32 {{ return bitcast<f32>(weights_arena[{w_off}u + z]); }}\n"
            if dtype == "int64":
                return f"fn read_{step_idx}(z: u32) -> i32 {{ return bitcast<i32>(weights_arena[{w_off}u + z]); }}\n"
            return f"fn read_{step_idx}(z: u32) -> u32 {{ return weights_arena[{w_off}u + z]; }}\n"

        ws = work_slot_id[step_idx]
        meta_idx = n_syms + ws
        load_u32 = (
            "atomicLoad(&work_arena_atomic[w])" if atomic_mode else "work_arena[w]"
        )
        load_u32_1 = (
            "atomicLoad(&work_arena_atomic[w + 1u])"
            if atomic_mode
            else "work_arena[w + 1u]"
        )
        if dtype == "float64":
            return (
                f"fn read_{step_idx}(z: u32) -> vec2<f32> {{\n"
                f"  let w: u32 = slot_meta[{meta_idx}u] + z * 2u;\n"
                f"  return vec2<f32>(bitcast<f32>({load_u32}), bitcast<f32>({load_u32_1}));\n"
                "}\n"
            )
        if dtype == "float32":
            return (
                f"fn read_{step_idx}(z: u32) -> f32 {{\n"
                f"  let w: u32 = slot_meta[{meta_idx}u] + z;\n"
                f"  return bitcast<f32>({load_u32});\n"
                "}\n"
            )
        if dtype == "int64":
            return (
                f"fn read_{step_idx}(z: u32) -> i32 {{\n"
                f"  let w: u32 = slot_meta[{meta_idx}u] + z;\n"
                f"  return bitcast<i32>({load_u32});\n"
                "}\n"
            )
        return (
            f"fn read_{step_idx}(z: u32) -> u32 {{\n"
            f"  let w: u32 = slot_meta[{meta_idx}u] + z;\n"
            f"  return {load_u32};\n"
            "}\n"
        )

    body = _emit_wgsl_eval_body(
        plan,
        step_idx,
        sym_shapes=sym_shapes,
        sym_ids=sym_ids,
        table_word_offsets=table_word_offsets,
    )
    return f"fn read_{step_idx}(z: u32) -> {ty} {{\n{body}\n}}\n"


def _emit_wgsl_eval_body(
    plan: typing.Any,
    i: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    table_word_offsets: typing.Mapping[int, int],
) -> str:
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    dtype = node.spec.dtype
    ty = _wgsl_type(dtype)
    if node.spec.size == 0:
        return f"  return {_wgsl_zero(dtype)};"

    shape = sym_shapes[i]
    c = [_sym_wgsl_coord("z", shape, ax, sym_ids) for ax in range(len(shape))]

    if node.op == "concat":
        axis = a["axis"]
        inner = _sym_product(shape[axis + 1 :])
        inner_expr = _sym_wgsl_expr(inner, sym_ids)
        row_width = _sym_wgsl_expr(_sym_product(shape[axis:]), sym_ids)
        if not all(sym_shapes[ch][axis].is_static for ch in args):
            lines = [
                f"  let row: u32 = z / ({row_width});",
                f"  let col: u32 = z % ({row_width});",
                "  var off: u32 = 0u;",
            ]
            for ch in args:
                w_expr = _sym_wgsl_expr(
                    _sym_product((sym_shapes[ch][axis], inner)), sym_ids
                )
                lines.append(f"  {{ let w: u32 = {w_expr};")
                lines.append(
                    f"    if (col < off + w) {{ return read_{ch}(row * w + (col - off)); }}"
                )
                lines.append("    off = off + w; }")
            lines.append(f"  return {_wgsl_zero(dtype)};")
            return "\n".join(lines)

        spans: list[tuple[int, int, int]] = []
        offset = 0
        for ch in args:
            w_ax = sym_shapes[ch][axis].factor
            if w_ax:
                spans.append((offset, w_ax, ch))
            offset += w_ax
        if not spans:
            return f"  return {_wgsl_zero(dtype)};"

        def emit_tree(begin: int, end: int) -> str:
            if end - begin == 1:
                start, w_ax, ch = spans[begin]
                idx = (
                    f"(row * ({w_ax}u * ({inner_expr})) "
                    f"+ (ax_coord - {start}u) * ({inner_expr}) + inner_coord)"
                )
                return f"    return read_{ch}({idx});"
            mid = (begin + end) // 2
            return (
                f"  if (ax_coord < {spans[mid][0]}u) {{\n"
                f"{emit_tree(begin, mid)}\n  }} else {{\n"
                f"{emit_tree(mid, end)}\n  }}"
            )

        return (
            f"  let row: u32 = z / ({row_width});\n"
            f"  let rem: u32 = z % ({row_width});\n"
            f"  let ax_coord: u32 = rem / ({inner_expr});\n"
            f"  let inner_coord: u32 = rem % ({inner_expr});\n"
            f"{emit_tree(0, len(spans))}"
        )

    if node.op in COMPARISONS:
        op_dtype = plan.steps[args[0]].node.spec.dtype
        op_ty = _wgsl_type(op_dtype)
        if op_dtype == "float64":
            cmp_expr = {
                "equal": "ds_cmp_eq(lhs, rhs)",
                "not_equal": "!ds_cmp_eq(lhs, rhs)",
                "greater": "ds_cmp_gt(lhs, rhs)",
                "greater_equal": "!ds_cmp_lt(lhs, rhs)",
                "less": "ds_cmp_lt(lhs, rhs)",
                "less_equal": "!ds_cmp_gt(lhs, rhs)",
            }[node.op]
        else:
            op_sym = {
                "equal": "==",
                "not_equal": "!=",
                "greater": ">",
                "greater_equal": ">=",
                "less": "<",
                "less_equal": "<=",
            }[node.op]
            cmp_expr = f"(lhs {op_sym} rhs)"
        return (
            f"  let lhs: {op_ty} = read_{args[0]}(z);\n"
            f"  let rhs: {op_ty} = read_{args[1]}(z);\n"
            f"  return select(0u, 1u, {cmp_expr});"
        )

    if node.op == "logical_not":
        return f"  return select(0u, 1u, read_{args[0]}(z) == 0u);"
    if node.op in ("logical_and", "logical_or"):
        op_sym = "&&" if node.op == "logical_and" else "||"
        return (
            f"  let lhs: bool = read_{args[0]}(z) != 0u;\n"
            f"  let rhs: bool = read_{args[1]}(z) != 0u;\n"
            f"  return select(0u, 1u, lhs {op_sym} rhs);"
        )
    if node.op == "where":
        return (
            f"  let cond: bool = read_{args[0]}(z) != 0u;\n"
            f"  let left_v: {ty} = read_{args[1]}(z);\n"
            f"  let right_v: {ty} = read_{args[2]}(z);\n"
            "  return select(right_v, left_v, cond);"
        )
    if node.op == "stop_gradient":
        return f"  return read_{args[0]}(z);"

    if node.op in (
        "reshape",
        "transpose",
        "slice",
        "broadcast",
        "gather",
        "indexed_gather",
    ):
        child = args[0]
        src_sym = sym_shapes[child]
        if node.op == "reshape":
            index = "z"
        elif node.op == "transpose":
            src = [c[a["axes"].index(ax)] for ax in range(len(src_sym))]
            index = _sym_wgsl_flat(src, src_sym, sym_ids)
        elif node.op == "slice":
            index = _sym_wgsl_flat(
                [
                    f"(({coord}) + {int(start)}u)"
                    for coord, (start, _) in zip(c, a["ranges"], strict=True)
                ],
                src_sym,
                sym_ids,
            )
        elif node.op == "broadcast":
            index = _sym_wgsl_flat([c[ax] for ax in a["axes"]], src_sym, sym_ids)
        else:
            table_w = table_word_offsets[i]
            c[a["axis"]] = (
                f"u32(bitcast<i32>(weights_arena[{table_w}u + {c[a['axis']]}]))"
            )
            index = _sym_wgsl_flat(c, src_sym, sym_ids)
        return f"  return read_{child}({index});"

    if node.op == "cast":
        src_dtype = plan.steps[args[0]].node.spec.dtype
        return f"  return {_wgsl_cast(f'read_{args[0]}(z)', src_dtype, dtype)};"

    if node.op == "add":
        if dtype == "float64":
            lines = [
                "  let zm: u32 = params.u2;",
                "  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);",
            ]
            for ch, factor in zip(args, a["coefficients"], strict=True):
                unit = _coeff_unit_sign(factor)
                if unit == 1:
                    term = f"read_{ch}(z)"
                elif unit == -1:
                    term = f"(-read_{ch}(z))"
                else:
                    lit = _wgsl_literal(dtype, factor)
                    term = f"ds_mul({lit}, read_{ch}(z), zm)"
                lines.append(f"  acc = ds_add(acc, {term}, zm);")
            lines.append("  return acc;")
            return "\n".join(lines)
        lines = [f"  var acc: {ty} = {_wgsl_zero(dtype)};"]
        for ch, factor in zip(args, a["coefficients"], strict=True):
            unit = _coeff_unit_sign(factor)
            if unit == 1:
                lines.append(f"  acc = acc + read_{ch}(z);")
            elif unit == -1:
                lines.append(f"  acc = acc - read_{ch}(z);")
            else:
                lit = _wgsl_literal(dtype, factor)
                lines.append(f"  acc = acc + ({lit} * read_{ch}(z));")
        lines.append("  return acc;")
        return "\n".join(lines)

    if node.op == "multiply":
        if dtype == "float64":
            return f"  return ds_mul(read_{args[0]}(z), read_{args[1]}(z), params.u2);"
        return f"  return read_{args[0]}(z) * read_{args[1]}(z);"

    if node.op == "divide":
        if dtype == "float64":
            return f"  return ds_div(read_{args[0]}(z), read_{args[1]}(z), params.u2);"
        if dtype == "float32":
            return f"  return safe_div_f32(read_{args[0]}(z), read_{args[1]}(z));"
        return (
            f"  let den: i32 = read_{args[1]}(z);\n"
            f"  if (den == 0i) {{ return 0i; }}\n"
            f"  return read_{args[0]}(z) / den;"
        )

    if node.op == "scaled_bilinear":
        if dtype == "float64":
            ops = ", ".join(f"(read_{ch}(z).x + read_{ch}(z).y)" for ch in args)
            return f"  return vec2<f32>(scaled_bilinear_f32({ops}), 0.0);"
        ops = ", ".join(f"read_{ch}(z)" for ch in args)
        return f"  return scaled_bilinear_f32({ops});"

    if node.op in TRANSCENDENTALS:
        x_expr = (
            f"(read_{args[0]}(z).x + read_{args[0]}(z).y)"
            if dtype == "float64"
            else f"read_{args[0]}(z)"
        )
        if node.op == "power":
            exp_val = (
                Fraction(*a["exponent"])
                if isinstance(a["exponent"], tuple)
                else Fraction(a["exponent"])
            )
            # Clamp only for fractional exponents (matching safe_pow_f32):
            # - negative fractional (e.g. -1/2, -3/2): clamp >= 1.0e-30 for inverseSqrt
            # - positive fractional (e.g. 1/2, 3/4): clamp >= 0.0 for sqrt without
            #   distorting normal FP32 values in (0, 1.0e-30)
            # - integer exponents: keep bare x (safe_div_f32 already guards x == 0)
            if exp_val.denominator > 1:
                base_var = "xp"
                clamp_floor = "1.0e-30" if exp_val < 0 else "0.0"
            else:
                base_var = "x"
                clamp_floor = None
            lowered = emit_rational_power_statements(
                base_var,
                exp_val,
                ctype="f32",
                one_literal="1.0",
                mul=lambda lhs, rhs: f"({lhs} * {rhs})",
                div=lambda lhs, rhs: f"safe_div_f32({lhs}, {rhs})",
                sqrt=lambda arg: f"sqrt({arg})",
                cbrt=None,
                rsqrt=lambda arg: f"inverseSqrt({arg})",
                decl_stmt=lambda var, expr: f"  let {var}: f32 = {expr};",
                prefix=f"pw_{i}",
            )
            if lowered is not None:
                setup_lines, expr = lowered
                res = f"vec2<f32>({expr}, 0.0)" if dtype == "float64" else expr
                body_lines = [f"  let x: f32 = {x_expr};"]
                if clamp_floor is not None:
                    body_lines.append(f"  let xp: f32 = max(x, {clamp_floor});")
                body_lines.extend(setup_lines)
                body_lines.append(f"  return {res};")
                return "\n".join(body_lines)
            exp_lit = _wgsl_f32_lit(float(exp_val))
            call = f"safe_pow_f32(x, {exp_lit})"
        elif node.op == "tanh":
            call = "safe_tanh_f32(x)"
        elif node.op == "erf":
            call = "safe_erf_f32(x)"
        elif node.op in ("abs", "fabs"):
            call = "abs(x)"
        elif node.op == "sqrt":
            call = "sqrt(max(x, 0.0))"
        elif node.op == "log":
            call = "log(max(x, 1.0e-30))"
        else:
            call = f"{node.op}(x)"
        res = f"vec2<f32>({call}, 0.0)" if dtype == "float64" else call
        return f"  let x: f32 = {x_expr};\n  return {res};"

    if node.op in BINARY_TRANSCENDENTALS:
        y_expr = (
            f"(read_{args[0]}(z).x + read_{args[0]}(z).y)"
            if dtype == "float64"
            else f"read_{args[0]}(z)"
        )
        x_expr = (
            f"(read_{args[1]}(z).x + read_{args[1]}(z).y)"
            if dtype == "float64"
            else f"read_{args[1]}(z)"
        )
        call = "length(vec2<f32>(y, x))" if node.op == "hypot" else f"{node.op}(y, x)"
        res = f"vec2<f32>({call}, 0.0)" if dtype == "float64" else call
        return f"  let y: f32 = {y_expr};\n  let x: f32 = {x_expr};\n  return {res};"

    if node.op == "einsum":
        domains: dict[str, SymDim] = {}
        for ch, labels in zip(args, a["labels"], strict=True):
            domains.update(zip(labels, sym_shapes[ch], strict=True))
        reduced = tuple(lbl for lbl in sorted(domains) if lbl not in a["output"])
        acc_dtype = _accumulation_dtype(plan, i)
        use_ds = dtype == "float64" or acc_dtype == "float64"

        # Hoist output coordinate decodes and per-operand base/stride values
        # once outside the reduction loops so inner iterations perform zero
        # integer divisions or modulos.
        z_stmts, z_coords = _hoist_wgsl_coords("zc", "z", shape, sym_ids)
        out_map = dict(zip(a["output"], z_coords, strict=True))
        lines = list(z_stmts)
        if use_ds:
            lines.append("  let zm: u32 = params.u2;")

        op_cur: list[str] = []
        op_red_strides: list[dict[str, tuple[str, bool]]] = []
        for op_idx, (ch, labels) in enumerate(zip(args, a["labels"], strict=True)):
            op_strides = _sym_strides(sym_shapes[ch])
            out_terms: list[tuple[str, SymDim]] = []
            red_by_lbl: dict[str, list[SymDim]] = {}
            for lbl, st in zip(labels, op_strides, strict=True):
                if lbl in out_map:
                    out_terms.append((out_map[lbl], st))
                else:
                    red_by_lbl.setdefault(lbl, []).append(st)
            base_expr = _sym_wgsl_offset_terms(out_terms, sym_ids)
            if base_expr == "0u":
                op_cur.append("0u")
            else:
                bvar = f"eb_{op_idx}"
                lines.append(f"  let {bvar}: u32 = {base_expr};")
                op_cur.append(bvar)
            stride_map: dict[str, tuple[str, bool]] = {}
            for m, lbl in enumerate(reduced):
                st_list = red_by_lbl.get(lbl)
                if not st_list:
                    continue
                if (
                    len(st_list) == 1
                    and st_list[0].is_static
                    and st_list[0].factor == 1
                ):
                    stride_map[lbl] = ("1u", True)
                else:
                    s_expr = _sym_wgsl_stride_sum(st_list, sym_ids)
                    svar = f"es_{op_idx}_{m}"
                    lines.append(f"  let {svar}: u32 = {s_expr};")
                    stride_map[lbl] = (svar, False)
            op_red_strides.append(stride_map)

        def _einsum_prod_expr(idx_exprs: list[str]) -> str:
            vals = [
                f"read_{ch}({idx})" for ch, idx in zip(args, idx_exprs, strict=True)
            ]
            if use_ds:
                prod_expr = _wgsl_cast(vals[0], dtype, "float64")
                for v in vals[1:]:
                    prod_expr = (
                        f"ds_mul({prod_expr}, {_wgsl_cast(v, dtype, 'float64')}, zm)"
                    )
                return prod_expr
            term = vals[0]
            for v in vals[1:]:
                term = f"({term} * {v})"
            return term

        unit = _coeff_unit_sign(a["coefficient"])
        if not reduced:
            prod_expr = _einsum_prod_expr(op_cur)
            if use_ds:
                lines.append(f"  let acc: vec2<f32> = {prod_expr};")
                if unit == 1:
                    scaled = "acc"
                elif unit == -1:
                    scaled = "(-acc)"
                else:
                    coeff = _wgsl_literal("float64", a["coefficient"])
                    scaled = f"ds_mul(acc, {coeff}, zm)"
                out_expr = (
                    scaled
                    if dtype == "float64"
                    else _wgsl_cast(scaled, "float64", dtype)
                )
                lines.append(f"  return {out_expr};")
            else:
                if unit == 1:
                    lines.append(f"  return {prod_expr};")
                elif unit == -1:
                    lines.append(f"  return -({prod_expr});")
                else:
                    coeff = _wgsl_literal(dtype, a["coefficient"])
                    lines.append(f"  return ({prod_expr}) * {coeff};")
            return "\n".join(lines)

        if use_ds:
            lines.append("  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);")
        else:
            lines.append(f"  var acc: {ty} = {_wgsl_zero(dtype)};")

        # Emit nested reduction loops, advancing operand offsets only at loop
        # levels whose reduced label actually indexes that operand.
        for m, lbl in enumerate(reduced):
            indent = "  " * (m + 1)
            r_end_expr = _sym_wgsl_expr(domains[lbl], sym_ids)
            rvar = f"r_{m}"
            lines.append(f"{indent}let re_{m}: u32 = {r_end_expr};")
            lines.append(
                f"{indent}for (var {rvar}: u32 = 0u; {rvar} < re_{m}; {rvar} = {rvar} + 1u) {{"
            )
            inner_indent = "  " * (m + 2)
            for op_idx in range(len(args)):
                entry = op_red_strides[op_idx].get(lbl)
                if entry is None:
                    continue
                svar, is_unit = entry
                step_term = rvar if is_unit else f"({rvar} * {svar})"
                prev = op_cur[op_idx]
                next_expr = step_term if prev == "0u" else f"({prev} + {step_term})"
                if m < len(reduced) - 1:
                    ovar = f"eo_{op_idx}_{m}"
                    lines.append(f"{inner_indent}let {ovar}: u32 = {next_expr};")
                    op_cur[op_idx] = ovar
                else:
                    op_cur[op_idx] = next_expr

        body_indent = "  " * (len(reduced) + 1)
        prod_expr = _einsum_prod_expr(op_cur)
        if use_ds:
            lines.append(f"{body_indent}acc = ds_add(acc, {prod_expr}, zm);")
        else:
            lines.append(f"{body_indent}acc = acc + ({prod_expr});")
        for m in reversed(range(len(reduced))):
            lines.append(f"{'  ' * (m + 1)}}}")

        if use_ds:
            if unit == 1:
                scaled = "acc"
            elif unit == -1:
                scaled = "(-acc)"
            else:
                coeff = _wgsl_literal("float64", a["coefficient"])
                scaled = f"ds_mul(acc, {coeff}, zm)"
            out_expr = (
                scaled if dtype == "float64" else _wgsl_cast(scaled, "float64", dtype)
            )
            lines.append(f"  return {out_expr};")
        else:
            if unit == 1:
                lines.append("  return acc;")
            elif unit == -1:
                lines.append("  return -acc;")
            else:
                coeff = _wgsl_literal(dtype, a["coefficient"])
                lines.append(f"  return acc * {coeff};")
        return "\n".join(lines)

    if node.op == "runtime_indexed_select":
        child, maps = args[0], args[1:]
        src_sym = sym_shapes[child]
        domain = c[0]
        selected: dict[int, str] = {}
        lines: list[str] = []
        for ordinal, (ax, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            raw_var = f"raw_{ordinal}"
            ext_expr = _sym_wgsl_expr(src_sym[ax], sym_ids)
            lines.append(f"  let {raw_var}: i32 = read_{mapping}({domain});")
            lines.append(
                f"  if ({raw_var} < 0i || u32({raw_var}) >= ({ext_expr})) {{ return {_wgsl_zero(dtype)}; }}"
            )
            selected[ax] = f"u32({raw_var})"
        coords: list[str] = []
        out_ax = 1
        for ax in range(len(src_sym)):
            if ax in selected:
                coords.append(selected[ax])
            else:
                coords.append(c[out_ax])
                out_ax += 1
        lines.append(
            f"  return read_{child}({_sym_wgsl_flat(coords, src_sym, sym_ids)});"
        )
        return "\n".join(lines)

    if node.op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        child, maps = args[0], args[1:]
        src_sym = sym_shapes[child]
        select_op = node.op == "runtime_cartesian_select"
        coords = list(c)
        lines = [] if select_op else [f"  var acc: {ty} = {_wgsl_zero(dtype)};"]
        for ordinal, (ax, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            pos = c[ax] if select_op else f"rl_{ordinal}"
            if not select_op:
                lines.append(
                    f"  for (var {pos}: u32 = 0u; {pos} < ({_sym_wgsl_expr(src_sym[ax], sym_ids)}); {pos} = {pos} + 1u) {{"
                )
            raw_var = f"raw_{ordinal}"
            ext_expr = _sym_wgsl_expr(src_sym[ax] if select_op else shape[ax], sym_ids)
            lines.append(f"  let {raw_var}: i32 = read_{mapping}({pos});")
            lines.append(
                f"  if ({raw_var} < 0i || u32({raw_var}) >= ({ext_expr})) {{ return {_wgsl_zero(dtype)}; }}"
            )
            coords[ax] = f"u32({raw_var})" if select_op else pos
            if not select_op:
                lines.append(f"  if (u32({raw_var}) == ({c[ax]})) {{")
        contrib = f"read_{child}({_sym_wgsl_flat(coords, src_sym, sym_ids)})"
        if select_op:
            lines.append(f"  return {contrib};")
        else:
            if dtype == "float64":
                lines.append(f"  acc = ds_add(acc, {contrib}, params.u2);")
            else:
                lines.append(f"  acc = acc + {contrib};")
            lines.extend("  }}" for _ in maps)
            lines.append("  return acc;")
        return "\n".join(lines)

    if node.op == "scatter_add":
        child = args[0]
        src_sym = sym_shapes[child]
        src_strides = _sym_strides(src_sym)
        axis = a["axis"]
        if src_sym[axis].is_static and src_sym[axis].factor == 0:
            return f"  return {_wgsl_zero(dtype)};"
        positions = a["positions"]
        z_stmts, z_coords = _hoist_wgsl_coords("zc", "z", shape, sym_ids)
        target = z_coords[axis]
        if positions and positions == tuple(
            range(positions[0], positions[0] + len(positions))
        ):
            start, stop = positions[0], positions[0] + len(positions)
            src = list(z_coords)
            src[axis] = f"(t - {start}u)"
            lines = list(z_stmts)
            lines.extend(
                [
                    f"  let t: u32 = {target};",
                    f"  if (t >= {start}u && t < {stop}u) {{",
                    f"    return read_{child}({_sym_wgsl_flat(src, src_sym, sym_ids)});",
                    "  }",
                    f"  return {_wgsl_zero(dtype)};",
                ]
            )
            return "\n".join(lines)
        table_w = table_word_offsets[i]
        target_extent = int(node.spec.shape[axis])
        lines = list(z_stmts)
        base_terms = [
            (z_coords[ax], src_strides[ax]) for ax in range(len(src_sym)) if ax != axis
        ]
        base_expr = _sym_wgsl_offset_terms(base_terms, sym_ids)
        if base_expr != "0u":
            lines.append(f"  let s_base: u32 = {base_expr};")
        ax_stride = src_strides[axis]
        if ax_stride.is_static and ax_stride.factor == 1:
            r_term = "r"
        else:
            lines.append(f"  let s_step: u32 = {_sym_wgsl_expr(ax_stride, sym_ids)};")
            r_term = "(r * s_step)"
        idx_expr = r_term if base_expr == "0u" else f"(s_base + {r_term})"
        add_stmt = (
            f"    acc = ds_add(acc, read_{child}({idx_expr}), params.u2);"
            if dtype == "float64"
            else f"    acc = acc + read_{child}({idx_expr});"
        )
        lines.extend(
            [
                f"  var acc: {ty} = {_wgsl_zero(dtype)};",
                f"  let t: u32 = {target};",
                f"  let beg: u32 = u32(bitcast<i32>(weights_arena[{table_w}u + t]));",
                f"  let end: u32 = u32(bitcast<i32>(weights_arena[{table_w}u + t + 1u]));",
                "  for (var q: u32 = beg; q < end; q = q + 1u) {",
                f"    let r: u32 = u32(bitcast<i32>(weights_arena[{table_w}u + {target_extent + 1}u + q]));",
                add_stmt,
                "  }",
                "  return acc;",
            ]
        )
        return "\n".join(lines)

    if node.op == "segment_sum":
        child = args[0]
        src_sym = sym_shapes[child]
        src_strides = _sym_strides(src_sym)
        table_w = table_word_offsets[i]
        axis = a["axis"]
        z_stmts, z_coords = _hoist_wgsl_coords("zc", "z", shape, sym_ids)
        lines = list(z_stmts)
        base_terms = [
            (z_coords[ax], src_strides[ax]) for ax in range(len(src_sym)) if ax != axis
        ]
        base_expr = _sym_wgsl_offset_terms(base_terms, sym_ids)
        if base_expr != "0u":
            lines.append(f"  let s_base: u32 = {base_expr};")
        ax_stride = src_strides[axis]
        if ax_stride.is_static and ax_stride.factor == 1:
            r_term = "r"
        else:
            lines.append(f"  let s_step: u32 = {_sym_wgsl_expr(ax_stride, sym_ids)};")
            r_term = "(r * s_step)"
        idx_expr = r_term if base_expr == "0u" else f"(s_base + {r_term})"
        add_stmt = (
            f"    acc = ds_add(acc, read_{child}({idx_expr}), params.u2);"
            if dtype == "float64"
            else f"    acc = acc + read_{child}({idx_expr});"
        )
        lines.extend(
            [
                f"  var acc: {ty} = {_wgsl_zero(dtype)};",
                f"  let s: u32 = {z_coords[axis]};",
                f"  let beg: u32 = u32(bitcast<i32>(weights_arena[{table_w}u + s]));",
                f"  let end: u32 = u32(bitcast<i32>(weights_arena[{table_w}u + s + 1u]));",
                "  for (var r: u32 = beg; r < end; r = r + 1u) {",
                add_stmt,
                "  }",
                "  return acc;",
            ]
        )
        return "\n".join(lines)

    if node.op == "cubic_spline_1d":
        x_step, c_step = args[0], args[1]
        x_sym = sym_shapes[x_step]
        c_sym = sym_shapes[c_step]
        m_intervals = c_sym[0].factor
        width = c_sym[1].factor
        deriv = int(a["deriv"])
        x_flat = _sym_wgsl_flat(c[:-1], x_sym, sym_ids)
        w_coord = c[-1]
        lower_val = float(Fraction(*a["lower"]))
        inv_h_val = float(Fraction(*a["inv_step"]))
        if dtype == "float64":
            lines = [
                f"  let x_ds: vec2<f32> = read_{x_step}({x_flat});",
                f"  let lower_ds: vec2<f32> = {_wgsl_ds_lit(lower_val)};",
                f"  let inv_h_ds: vec2<f32> = {_wgsl_ds_lit(inv_h_val)};",
                "  let u_raw_ds: vec2<f32> = ds_mul(ds_add(x_ds, vec2<f32>(-lower_ds.x, -lower_ds.y), 0u), inv_h_ds, 0u);",
                "  let u_raw: f32 = u_raw_ds.x + u_raw_ds.y;",
            ]
            if deriv >= 1:
                lines.append(
                    f"  if (u_raw < 0.0 || u_raw >= {float(m_intervals):.1f}) {{ return {_wgsl_zero(dtype)}; }}"
                )
            lines.extend(
                [
                    f"  let u_clamped: f32 = clamp(u_raw, 0.0, {float(m_intervals):.1f});",
                    f"  let s_idx: u32 = min(u32(floor(u_clamped)), {m_intervals - 1}u);",
                    "  let u_c_ds: vec2<f32> = select(u_raw_ds, vec2<f32>(u_clamped, 0.0), u_raw < 0.0 || u_raw > "
                    + f"{float(m_intervals):.1f});",
                    "  let dt_ds: vec2<f32> = ds_add(u_c_ds, vec2<f32>(-f32(s_idx), 0.0), 0u);",
                    f"  let base: u32 = ((s_idx * {width}u) + ({w_coord})) * 4u;",
                ]
            )
            if deriv == 0:
                lines.extend(
                    [
                        f"  let a0: vec2<f32> = read_{c_step}(base);",
                        f"  let a1: vec2<f32> = read_{c_step}(base + 1u);",
                        f"  let a2: vec2<f32> = read_{c_step}(base + 2u);",
                        f"  let a3: vec2<f32> = read_{c_step}(base + 3u);",
                        "  let t2: vec2<f32> = ds_add(a2, ds_mul(dt_ds, a3, 0u), 0u);",
                        "  let t1: vec2<f32> = ds_add(a1, ds_mul(dt_ds, t2, 0u), 0u);",
                        "  return ds_add(a0, ds_mul(dt_ds, t1, 0u), 0u);",
                    ]
                )
            elif deriv == 1:
                lines.extend(
                    [
                        f"  let a1: vec2<f32> = read_{c_step}(base + 1u);",
                        f"  let a2: vec2<f32> = read_{c_step}(base + 2u);",
                        f"  let a3: vec2<f32> = read_{c_step}(base + 3u);",
                        "  let c2: vec2<f32> = ds_mul(vec2<f32>(2.0, 0.0), a2, 0u);",
                        "  let c3: vec2<f32> = ds_mul(vec2<f32>(3.0, 0.0), a3, 0u);",
                        "  let p1: vec2<f32> = ds_add(a1, ds_mul(dt_ds, ds_add(c2, ds_mul(dt_ds, c3, 0u), 0u), 0u), 0u);",
                        "  return ds_mul(p1, inv_h_ds, 0u);",
                    ]
                )
            elif deriv == 2:
                lines.extend(
                    [
                        f"  let a2: vec2<f32> = read_{c_step}(base + 2u);",
                        f"  let a3: vec2<f32> = read_{c_step}(base + 3u);",
                        "  let c2: vec2<f32> = ds_mul(vec2<f32>(2.0, 0.0), a2, 0u);",
                        "  let c3: vec2<f32> = ds_mul(vec2<f32>(6.0, 0.0), a3, 0u);",
                        "  let p2: vec2<f32> = ds_add(c2, ds_mul(dt_ds, c3, 0u), 0u);",
                        "  let ih2: vec2<f32> = ds_mul(inv_h_ds, inv_h_ds, 0u);",
                        "  return ds_mul(p2, ih2, 0u);",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"  let a3: vec2<f32> = read_{c_step}(base + 3u);",
                        "  let ih2: vec2<f32> = ds_mul(inv_h_ds, inv_h_ds, 0u);",
                        "  let ih3: vec2<f32> = ds_mul(ih2, inv_h_ds, 0u);",
                        "  return ds_mul(ds_mul(vec2<f32>(6.0, 0.0), a3, 0u), ih3, 0u);",
                    ]
                )
            return "\n".join(lines)

        lower_f = _wgsl_f32_lit(lower_val)
        inv_h_f = _wgsl_f32_lit(inv_h_val)
        lines = [
            f"  let x_val: f32 = read_{x_step}({x_flat});",
            f"  let u_raw: f32 = (x_val - {lower_f}) * {inv_h_f};",
        ]
        if deriv >= 1:
            lines.append(
                f"  if (u_raw < 0.0 || u_raw >= {float(m_intervals):.1f}) {{ return {_wgsl_zero(dtype)}; }}"
            )
        lines.extend(
            [
                f"  let u_clamped: f32 = clamp(u_raw, 0.0, {float(m_intervals):.1f});",
                f"  let s_idx: u32 = min(u32(floor(u_clamped)), {m_intervals - 1}u);",
                "  let dt: f32 = u_clamped - f32(s_idx);",
                f"  let base: u32 = ((s_idx * {width}u) + ({w_coord})) * 4u;",
            ]
        )
        if deriv == 0:
            lines.extend(
                [
                    f"  let a0: f32 = read_{c_step}(base);",
                    f"  let a1: f32 = read_{c_step}(base + 1u);",
                    f"  let a2: f32 = read_{c_step}(base + 2u);",
                    f"  let a3: f32 = read_{c_step}(base + 3u);",
                    "  let res_f: f32 = a0 + dt * (a1 + dt * (a2 + dt * a3));",
                ]
            )
        elif deriv == 1:
            lines.extend(
                [
                    f"  let a1: f32 = read_{c_step}(base + 1u);",
                    f"  let a2: f32 = read_{c_step}(base + 2u);",
                    f"  let a3: f32 = read_{c_step}(base + 3u);",
                    f"  let res_f: f32 = (a1 + dt * (2.0 * a2 + 3.0 * a3 * dt)) * {inv_h_f};",
                ]
            )
        elif deriv == 2:
            lines.extend(
                [
                    f"  let a2: f32 = read_{c_step}(base + 2u);",
                    f"  let a3: f32 = read_{c_step}(base + 3u);",
                    f"  let res_f: f32 = (2.0 * a2 + 6.0 * a3 * dt) * ({inv_h_f} * {inv_h_f});",
                ]
            )
        else:
            lines.extend(
                [
                    f"  let a3: f32 = read_{c_step}(base + 3u);",
                    f"  let res_f: f32 = (6.0 * a3) * ({inv_h_f} * {inv_h_f} * {inv_h_f});",
                ]
            )
        lines.append("  return res_f;")
        return "\n".join(lines)

    if node.op == "reduce":
        child = args[0]
        src_sym = sym_shapes[child]
        src_strides = _sym_strides(src_sym)
        reduced_axes = tuple(a["axes"])
        reduced_set = set(reduced_axes)
        acc_dtype = _accumulation_dtype(plan, i)
        use_ds = dtype == "float64" or acc_dtype == "float64"

        z_stmts, z_coords = _hoist_wgsl_coords("zc", "z", shape, sym_ids)
        lines = list(z_stmts)
        if use_ds:
            lines.append("  let zm: u32 = params.u2;")

        base_terms: list[tuple[str, SymDim]] = []
        d_pos = 0
        for ax in range(len(src_sym)):
            if ax not in reduced_set:
                base_terms.append((z_coords[d_pos], src_strides[ax]))
                d_pos += 1
        base_expr = _sym_wgsl_offset_terms(base_terms, sym_ids)
        if base_expr == "0u":
            cur_off = "0u"
        else:
            lines.append(f"  let r_base: u32 = {base_expr};")
            cur_off = "r_base"

        # Coalesce contiguous ascending reduced axes into a single flat stride
        # span while preserving exact axis order when axes are non-monotonic.
        red_spans: list[tuple[SymDim, SymDim]] = []
        idx_ax = 0
        while idx_ax < len(reduced_axes):
            start_ax = reduced_axes[idx_ax]
            end_ax = start_ax
            while (
                idx_ax + 1 < len(reduced_axes)
                and reduced_axes[idx_ax + 1] == end_ax + 1
            ):
                idx_ax += 1
                end_ax = reduced_axes[idx_ax]
            span_dim = _sym_product(src_sym[start_ax : end_ax + 1])
            red_spans.append((span_dim, src_strides[end_ax]))
            idx_ax += 1

        if not red_spans:
            val = f"read_{child}({cur_off})"
            if use_ds:
                contrib = _wgsl_cast(val, dtype, "float64")
                out_expr = (
                    contrib
                    if dtype == "float64"
                    else _wgsl_cast(contrib, "float64", dtype)
                )
                lines.append(f"  return {out_expr};")
            else:
                lines.append(f"  return {val};")
            return "\n".join(lines)

        if use_ds:
            lines.append("  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);")
        else:
            lines.append(f"  var acc: {ty} = {_wgsl_zero(dtype)};")

        stride_vars: list[tuple[str, bool]] = []
        for m, (_, span_stride) in enumerate(red_spans):
            if span_stride.is_static and span_stride.factor == 1:
                stride_vars.append(("1u", True))
            else:
                svar = f"rs_{m}"
                lines.append(
                    f"  let {svar}: u32 = {_sym_wgsl_expr(span_stride, sym_ids)};"
                )
                stride_vars.append((svar, False))

        for m, (span_dim, _) in enumerate(red_spans):
            indent = "  " * (m + 1)
            rvar = f"r_{m}"
            lines.append(
                f"{indent}let re_{m}: u32 = {_sym_wgsl_expr(span_dim, sym_ids)};"
            )
            lines.append(
                f"{indent}for (var {rvar}: u32 = 0u; {rvar} < re_{m}; {rvar} = {rvar} + 1u) {{"
            )
            svar, is_unit = stride_vars[m]
            step_term = rvar if is_unit else f"({rvar} * {svar})"
            next_expr = step_term if cur_off == "0u" else f"({cur_off} + {step_term})"
            if m < len(red_spans) - 1:
                ovar = f"ro_{m}"
                lines.append(f"{'  ' * (m + 2)}let {ovar}: u32 = {next_expr};")
                cur_off = ovar
            else:
                cur_off = next_expr

        body_indent = "  " * (len(red_spans) + 1)
        if use_ds:
            contrib = _wgsl_cast(f"read_{child}({cur_off})", dtype, "float64")
            lines.append(f"{body_indent}acc = ds_add(acc, {contrib}, zm);")
        else:
            lines.append(f"{body_indent}acc = acc + read_{child}({cur_off});")
        for m in reversed(range(len(red_spans))):
            lines.append(f"{'  ' * (m + 1)}}}")

        if use_ds:
            out_expr = (
                "acc" if dtype == "float64" else _wgsl_cast("acc", "float64", dtype)
            )
            lines.append(f"  return {out_expr};")
        else:
            lines.append("  return acc;")
        return "\n".join(lines)

    raise ValueError(f"unsupported dynamic WebGPU WGSL primitive: {node.op}")


def _collect_reachable_readers(
    plan: typing.Any, root_steps: typing.Iterable[int]
) -> list[int]:
    """Return topologically sorted step indices whose read_k() helper is needed."""
    needed: set[int] = set()
    stack = list(root_steps)
    while stack:
        idx = stack.pop()
        if idx in needed:
            continue
        needed.add(idx)
        step = plan.steps[idx]
        if step.virtual:
            for ch in step.inputs:
                if ch not in needed:
                    stack.append(ch)
    return sorted(needed)


def emit_webgpu_dynamic_bundle(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    static_input_names: typing.Iterable[str] = (),
    index_target_symbols: typing.Mapping[str, str] | None = None,
    weight_storage_dtype: str = "float32",
    shared_weights_layout: typing.Mapping[str, typing.Any] | None = None,
) -> WebGpuDynamicBundle:
    """Emit portable WebGPU 1.0 WGSL kernels and a JSON dispatch plan for a dynamic TensorPlan.

    The emitted ``weights_copies`` table references the exact byte offsets inside
    the ``weights.bin`` produced by :func:`pack_cpu_resident_dynamic_bundle` so
    CPU/WASM and WebGPU share a single external weight file with zero duplication.
    When ``shared_weights_layout`` is provided, static weights reuse the exact
    byte offsets from that layout and any non-uniform constants or index tables
    are embedded inline in ``plan_json["inline_static_copies"]``.
    """
    if weight_storage_dtype not in ("float32", "float16"):
        raise ValueError("weight_storage_dtype must be 'float32' or 'float16'")
    for step in plan.steps:
        if (
            not step.virtual
            and step.layout is not None
            and not step.layout.is_c_contiguous
        ):
            raise ValueError("WebGPU emitter requires C-contiguous layouts")

    static_names = frozenset(static_input_names)
    sym_order = tuple(symbol_order)
    sym_ids = {s: idx for idx, s in enumerate(sym_order)}
    n_syms = len(sym_order)
    sym_shapes, trace_extents = propagate_symbolic_shapes(
        plan,
        dynamic_axes,
        sym_order,
        index_target_symbols=index_target_symbols,
    )

    output_step_set = {idx for _, idx in plan.outputs}
    uniform_constants: dict[int, typing.Any] = {}
    for i, step in enumerate(plan.steps):
        if i in output_step_set:
            continue
        if step.node.op == "constant":
            is_unif, val = _uniform_constant_value(step.node)
            if is_unif:
                uniform_constants[i] = val

    # 1. Pack immutable weights_arena (non-uniform constants + index tables + static weights)
    #    while mirroring the exact blob_cursor layout of cpu_resident_dynamic_emit.py.
    weight_word_offsets: dict[int, int] = {}
    table_word_offsets: dict[int, int] = {}
    weights_copies: list[dict[str, typing.Any]] = []
    inline_static_copies: list[dict[str, typing.Any]] = []
    weights_word_cursor = 0
    blob_cursor = 0
    use_shared_weights = shared_weights_layout is not None
    shared_by_name: dict[str, typing.Mapping[str, typing.Any]] = {}
    if use_shared_weights:
        assert shared_weights_layout is not None
        shared_by_name = {
            str(entry["name"]): entry for entry in shared_weights_layout["weights"]
        }

    def alloc_weight_words(n_words: int) -> int:
        nonlocal weights_word_cursor
        aligned = (n_words + 3) & ~3
        off = weights_word_cursor
        weights_word_cursor += aligned
        return off

    for i, step in enumerate(plan.steps):
        node = step.node
        if node.op == "constant" and node.spec.size and i not in uniform_constants:
            dt = node.spec.dtype
            count = int(node.spec.size)
            blob_nbytes = int(count * node.spec.itemsize)
            w_off = alloc_weight_words(count * _wgsl_words(dt))
            weight_word_offsets[i] = w_off
            dst_dt = (
                "ds_f32"
                if dt == "float64"
                else ("i32" if dt == "int64" else ("u32" if dt == "bool" else "f32"))
            )
            if use_shared_weights:
                vals = node.attrs["values"]
                if dt == "bool":
                    raw = bytes(1 if v else 0 for v in vals)
                elif dt == "int64":
                    raw = struct.pack(f"<{len(vals)}q", *(int(v) for v in vals))
                elif dt == "float32":
                    raw = struct.pack(
                        f"<{len(vals)}f", *(float(Fraction(*pair)) for pair in vals)
                    )
                else:
                    raw = struct.pack(
                        f"<{len(vals)}d", *(float(Fraction(*pair)) for pair in vals)
                    )
                inline_static_copies.append(
                    {
                        "kind": "constant",
                        "arena_word_offset": w_off,
                        "src_dtype": dt,
                        "dst_dtype": dst_dt,
                        "count": count,
                        "data_b64": base64.b64encode(raw).decode("ascii"),
                    }
                )
            else:
                weights_copies.append(
                    {
                        "kind": "constant",
                        "arena_word_offset": w_off,
                        "blob_byte_offset": blob_cursor,
                        "blob_nbytes": blob_nbytes,
                        "src_dtype": dt,
                        "dst_dtype": dst_dt,
                        "count": count,
                    }
                )
                blob_cursor += blob_nbytes
        table_vals = _index_table_values(node)
        if table_vals:
            count = len(table_vals)
            blob_nbytes = count * 8
            w_off = alloc_weight_words(count)
            table_word_offsets[i] = w_off
            if use_shared_weights:
                raw = struct.pack(f"<{len(table_vals)}q", *(int(v) for v in table_vals))
                inline_static_copies.append(
                    {
                        "kind": "index_table",
                        "arena_word_offset": w_off,
                        "src_dtype": "int64",
                        "dst_dtype": "i32",
                        "count": count,
                        "data_b64": base64.b64encode(raw).decode("ascii"),
                    }
                )
            else:
                weights_copies.append(
                    {
                        "kind": "index_table",
                        "arena_word_offset": w_off,
                        "blob_byte_offset": blob_cursor,
                        "blob_nbytes": blob_nbytes,
                        "src_dtype": "int64",
                        "dst_dtype": "i32",
                        "count": count,
                    }
                )
                blob_cursor += blob_nbytes

    for step_idx in plan.inputs:
        node = plan.steps[step_idx].node
        name = node.attrs["name"]
        if name not in static_names:
            continue
        dt = node.spec.dtype
        count = int(node.spec.size)
        use_fp16 = weight_storage_dtype == "float16" and dt == "float32"
        src_dt = "float16" if use_fp16 else dt
        blob_nbytes = count * 2 if use_fp16 else int(count * node.spec.itemsize)
        if use_shared_weights:
            ref = shared_by_name.get(name)
            if ref is None:
                raise ValueError(
                    f"weight {name!r} is missing from shared_weights_layout"
                )
            if (
                list(ref["shape"]) != list(node.spec.shape)
                or ref["dtype"] != dt
                or ref["storage_dtype"] != src_dt
                or int(ref["blob_nbytes"]) != blob_nbytes
            ):
                raise ValueError(
                    f"weight {name!r} metadata mismatches shared_weights_layout"
                )
            entry_blob_offset = int(ref["blob_offset"])
        else:
            entry_blob_offset = blob_cursor
            blob_cursor += blob_nbytes
        w_off = alloc_weight_words(count * _wgsl_words(dt))
        weight_word_offsets[step_idx] = w_off
        weights_copies.append(
            {
                "kind": "weight",
                "name": name,
                "arena_word_offset": w_off,
                "blob_byte_offset": entry_blob_offset,
                "blob_nbytes": blob_nbytes,
                "src_dtype": src_dt,
                "dst_dtype": "ds_f32"
                if dt == "float64"
                else ("i32" if dt == "int64" else ("u32" if dt == "bool" else "f32")),
                "count": count,
            }
        )
    if use_shared_weights:
        assert shared_weights_layout is not None
        blob_cursor = int(shared_weights_layout["nbytes"])

    # 2. Assign work_arena slot IDs for all non-virtual mutable steps (both static & dynamic).
    work_slot_id: dict[int, int] = {}
    work_slots: list[dict[str, typing.Any]] = []
    full_life = len(plan.steps)
    input_slots: dict[str, dict[str, typing.Any]] = {}
    output_slots: dict[str, dict[str, typing.Any]] = {}

    for i, step in enumerate(plan.steps):
        if step.virtual or i in uniform_constants or i in weight_word_offsets:
            continue
        total = _sym_product(sym_shapes[i])
        sid = -1 if total.sym is None else sym_ids[total.sym]
        dt = step.node.spec.dtype
        words_per_unit = int(total.factor * _wgsl_words(dt))
        first = 0 if step.node.op == "input" else i
        last = full_life if step.node.op == "input" else int(step.last_use)
        slot = len(work_slots)
        work_slot_id[i] = slot
        work_slots.append(
            {
                "slot": slot,
                "step": i,
                "sym_id": sid,
                "words_per_unit": words_per_unit,
                "first_step": first,
                "last_step": last,
                "dtype": dt,
            }
        )

    for step_idx in plan.inputs:
        node = plan.steps[step_idx].node
        name = node.attrs["name"]
        if name in static_names:
            continue
        slot = work_slot_id[step_idx]
        total = _sym_product(sym_shapes[step_idx])
        input_slots[name] = {
            "slot": slot,
            "dtype": node.spec.dtype,
            "sym_id": -1 if total.sym is None else sym_ids[total.sym],
            "elements_per_unit": int(total.factor),
            "words_per_elem": _wgsl_words(node.spec.dtype),
        }

    output_copy_slots: dict[int, int] = {}
    for name, step_idx in plan.outputs:
        node = plan.steps[step_idx].node
        total = _sym_product(sym_shapes[step_idx])
        if step_idx in work_slot_id:
            slot = work_slot_id[step_idx]
        else:
            # Public outputs that live in weights_arena (constants / static weights)
            # or virtual steps get a dedicated work_arena output slot + copy dispatch
            # so WebGPU runtimes always read outputs from work_arena.
            slot = output_copy_slots.get(step_idx)
            if slot is None:
                dt = node.spec.dtype
                sid = -1 if total.sym is None else sym_ids[total.sym]
                words_per_unit = int(total.factor * _wgsl_words(dt))
                slot = len(work_slots)
                output_copy_slots[step_idx] = slot
                work_slots.append(
                    {
                        "slot": slot,
                        "step": step_idx,
                        "sym_id": sid,
                        "words_per_unit": words_per_unit,
                        "first_step": step_idx,
                        "last_step": full_life,
                        "dtype": dt,
                    }
                )
        output_slots[name] = {
            "slot": slot,
            "dtype": node.spec.dtype,
            "sym_id": -1 if total.sym is None else sym_ids[total.sym],
            "elements_per_unit": int(total.factor),
            "words_per_elem": _wgsl_words(node.spec.dtype),
        }

    # 3. Classify every materialized compute step into dispatches + WGSL kernels.
    dispatches: list[dict[str, typing.Any]] = []
    main_step_kernels: list[str] = []
    atomic_step_kernels: list[str] = []
    main_read_roots: list[int] = []
    atomic_read_roots: list[int] = []
    uses_shared_gemm = False
    gemm_dispatches = 0
    scatter_dispatches = 0

    for i, step in enumerate(plan.steps):
        node = step.node
        if step.virtual or i in uniform_constants or node.op in ("input", "constant"):
            continue
        total_dim = _sym_product(sym_shapes[i])
        if total_dim.is_static and total_dim.factor == 0:
            continue
        dt = node.spec.dtype
        out_slot = work_slot_id[i]
        out_meta_idx = n_syms + out_slot

        # 3a. Shared tiled FP32 GEMM dispatch!
        # Exclude uniform-constant and virtual operands, which have no arena slot
        # and are read inline via read_<step>(z) in the general elementwise fallback.
        if (
            step.gemm.startswith("direct-")
            and dt == "float32"
            and _accumulation_dtype(plan, i) == "float32"
            and step.inputs[0] not in uniform_constants
            and step.inputs[1] not in uniform_constants
            and not plan.steps[step.inputs[0]].virtual
            and not plan.steps[step.inputs[1]].virtual
        ):
            b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
            if step.gemm.startswith("direct-swap-"):
                left_step, right_step = step.inputs[1], step.inputs[0]
                flags_str = step.gemm.removeprefix("direct-swap-")
                m_eff, n_eff = n_dim, m_dim
            else:
                left_step, right_step = step.inputs[0], step.inputs[1]
                flags_str = step.gemm.removeprefix("direct-")
                m_eff, n_eff = m_dim, n_dim
            trans_a = flags_str[0] == "T"
            trans_b = flags_str[1] == "T"
            a_is_w = left_step in weight_word_offsets
            b_is_w = right_step in weight_word_offsets
            alpha = (
                float(Fraction(*node.attrs["coefficient"]))
                if isinstance(node.attrs["coefficient"], tuple)
                else float(node.attrs["coefficient"])
            )
            dispatches.append(
                {
                    "kind": "gemm_f32",
                    "module": "main",
                    "entry_point": "gqc_gemm_f32",
                    "step": i,
                    "a_is_weight": a_is_w,
                    "a_ref": weight_word_offsets[left_step]
                    if a_is_w
                    else work_slot_id[left_step],
                    "b_is_weight": b_is_w,
                    "b_ref": weight_word_offsets[right_step]
                    if b_is_w
                    else work_slot_id[right_step],
                    "c_slot": out_slot,
                    "trans_a": trans_a,
                    "trans_b": trans_b,
                    "batch": _sym_dim_json(b_dim, sym_ids),
                    "m": _sym_dim_json(m_eff, sym_ids),
                    "n": _sym_dim_json(n_eff, sym_ids),
                    "k": _sym_dim_json(k_dim, sym_ids),
                    "alpha": alpha,
                }
            )
            uses_shared_gemm = True
            gemm_dispatches += 1
            continue

        # 3b. Parallel atomic scatter-add / scatter-max (FP32)!
        if (
            node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max")
            and dt == "float32"
        ):
            is_max = node.op == "runtime_indexed_max"
            src_step = step.inputs[1] if is_max else step.inputs[0]
            maps = step.inputs[2:] if is_max else step.inputs[1:]
            src_sym = sym_shapes[src_step]
            dst_sym = sym_shapes[i]
            src_total_dim = _sym_product(src_sym)

            if is_max:
                # Emit init pass in main module copying step.inputs[0] -> dst slot.
                main_read_roots.append(step.inputs[0])
                init_ep = f"gqc_init_{i}"
                main_step_kernels.append(
                    f"@compute @workgroup_size(128, 1, 1)\n"
                    f"fn {init_ep}(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n"
                    "  let z: u32 = (wg_id.y * params.u1 + wg_id.x) * 128u + lid.x;\n"
                    "  if (z >= params.u0) { return; }\n"
                    f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(read_{step.inputs[0]}(z));\n"
                    "}\n"
                )
                dispatches.append(
                    {
                        "kind": "elementwise",
                        "module": "main",
                        "entry_point": init_ep,
                        "step": i,
                        "total": _sym_dim_json(total_dim, sym_ids),
                        "workgroup_size": 128,
                    }
                )
            else:
                dispatches.append(
                    {
                        "kind": "clear_slot",
                        "step": i,
                        "slot": out_slot,
                    }
                )

            atomic_read_roots.append(src_step)
            atomic_read_roots.extend(maps)
            c_src = [
                _sym_wgsl_coord("z", src_sym, ax, sym_ids) for ax in range(len(src_sym))
            ]
            domain = c_src[0]
            selected: dict[int, str] = {}
            guard_lines: list[str] = []
            for ordinal, (ax, mapping) in enumerate(
                zip(node.attrs["axes"], maps, strict=True)
            ):
                raw_var = f"raw_{ordinal}"
                ext_expr = _sym_wgsl_expr(dst_sym[ax], sym_ids)
                guard_lines.append(f"  let {raw_var}: i32 = read_{mapping}({domain});")
                guard_lines.append(
                    f"  if ({raw_var} < 0i || u32({raw_var}) >= ({ext_expr})) {{ return; }}"
                )
                selected[ax] = f"u32({raw_var})"
            dst_coords: list[str] = []
            src_ax = 1
            for ax in range(len(dst_sym)):
                if ax in selected:
                    dst_coords.append(selected[ax])
                else:
                    dst_coords.append(c_src[src_ax])
                    src_ax += 1
            dst_flat = _sym_wgsl_flat(dst_coords, dst_sym, sym_ids)
            atomic_fn = "atomic_max_f32" if is_max else "atomic_add_f32"
            ep = f"gqc_step_{i}"
            atomic_step_kernels.append(
                f"@compute @workgroup_size(128, 1, 1)\n"
                f"fn {ep}(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n"
                "  let z: u32 = (wg_id.y * params.u1 + wg_id.x) * 128u + lid.x;\n"
                "  if (z >= params.u0) { return; }\n"
                f"{chr(10).join(guard_lines)}\n"
                f"  let dst_idx: u32 = slot_meta[{out_meta_idx}u] + ({dst_flat});\n"
                f"  let val: f32 = read_{src_step}(z);\n"
                f"  {atomic_fn}(dst_idx, val);\n"
                "}\n"
            )
            dispatches.append(
                {
                    "kind": "scatter_atomic",
                    "module": "atomic",
                    "entry_point": ep,
                    "step": i,
                    "total": _sym_dim_json(src_total_dim, sym_ids),
                    "workgroup_size": 128,
                }
            )
            scatter_dispatches += 1
            continue

        # 3c. Non-FP32 runtime_indexed_scatter_add (e.g. rare float64 scatter): pull-based per-dst loop.
        if node.op == "runtime_indexed_scatter_add":
            src_step = step.inputs[0]
            maps = step.inputs[1:]
            src_sym = sym_shapes[src_step]
            dst_sym = sym_shapes[i]
            src_strides = _sym_strides(src_sym)
            main_read_roots.append(src_step)
            main_read_roots.extend(maps)
            # Hoist destination coordinate decodes, target i32 indices, and
            # loop-invariant source inner offset/stride outside the edge loop.
            dst_stmts, dst_coords = _hoist_wgsl_coords("dc", "z", dst_sym, sym_ids)
            dom_len = _sym_wgsl_expr(src_sym[0], sym_ids)
            axes = tuple(node.attrs["axes"])
            hoist_lines = list(dst_stmts)
            cond_parts: list[str] = []
            for ordinal, (ax, m) in enumerate(zip(axes, maps, strict=True)):
                hoist_lines.append(f"  let tgt_{ordinal}: i32 = i32({dst_coords[ax]});")
                cond_parts.append(f"(read_{m}(d) == tgt_{ordinal})")
            conds = " && ".join(cond_parts)
            inner_terms = [
                (dst_coords[ax], st)
                for ax, st in zip(
                    (k for k in range(len(dst_sym)) if k not in axes),
                    src_strides[1:],
                    strict=True,
                )
            ]
            inner_expr = _sym_wgsl_offset_terms(inner_terms, sym_ids)
            s0 = src_strides[0]
            if s0.is_static and s0.factor == 1:
                d_term = "d"
            else:
                hoist_lines.append(
                    f"  let src_s0: u32 = {_sym_wgsl_expr(s0, sym_ids)};"
                )
                d_term = "(d * src_s0)"
            if inner_expr == "0u":
                src_flat = d_term
            else:
                hoist_lines.append(f"  let src_in: u32 = {inner_expr};")
                src_flat = f"({d_term} + src_in)"
            ty = _wgsl_type(dt)
            add_stmt = (
                f"      acc = ds_add(acc, read_{src_step}({src_flat}), params.u2);"
                if dt == "float64"
                else f"      acc = acc + read_{src_step}({src_flat});"
            )
            store_stmt = (
                f"  let w: u32 = slot_meta[{out_meta_idx}u] + z * 2u;\n"
                "  work_arena[w] = bitcast<u32>(acc.x);\n"
                "  work_arena[w + 1u] = bitcast<u32>(acc.y);"
                if dt == "float64"
                else f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(acc);"
            )
            hoist_block = ("\n".join(hoist_lines) + "\n") if hoist_lines else ""
            ep = f"gqc_step_{i}"
            main_step_kernels.append(
                f"@compute @workgroup_size(128, 1, 1)\n"
                f"fn {ep}(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n"
                "  let z: u32 = (wg_id.y * params.u1 + wg_id.x) * 128u + lid.x;\n"
                "  if (z >= params.u0) { return; }\n"
                f"{hoist_block}"
                f"  var acc: {ty} = {_wgsl_zero(dt)};\n"
                f"  let d_end: u32 = {dom_len};\n"
                "  for (var d: u32 = 0u; d < d_end; d = d + 1u) {\n"
                f"    if ({conds}) {{\n{add_stmt}\n    }}\n"
                "  }\n"
                f"{store_stmt}\n"
                "}\n"
            )
            dispatches.append(
                {
                    "kind": "elementwise",
                    "module": "main",
                    "entry_point": ep,
                    "step": i,
                    "total": _sym_dim_json(total_dim, sym_ids),
                    "workgroup_size": 128,
                }
            )
            continue

        # 3d. General materialized elementwise / reduction / contraction step!
        main_read_roots.extend(step.inputs)
        body = _emit_wgsl_eval_body(
            plan,
            i,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            table_word_offsets=table_word_offsets,
        )
        ty = _wgsl_type(dt)
        if dt == "float64":
            store_code = (
                f"  let out_v: vec2<f32> = eval_{i}(z);\n"
                f"  let w: u32 = slot_meta[{out_meta_idx}u] + z * 2u;\n"
                "  work_arena[w] = bitcast<u32>(out_v.x);\n"
                "  work_arena[w + 1u] = bitcast<u32>(out_v.y);"
            )
        elif dt == "float32":
            store_code = (
                f"  let out_v: f32 = eval_{i}(z);\n"
                f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(out_v);"
            )
        elif dt == "int64":
            store_code = (
                f"  let out_v: i32 = eval_{i}(z);\n"
                f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(out_v);"
            )
        else:
            store_code = (
                f"  let out_v: u32 = eval_{i}(z);\n"
                f"  work_arena[slot_meta[{out_meta_idx}u] + z] = out_v;"
            )
        ep = f"gqc_step_{i}"
        main_step_kernels.append(
            f"fn eval_{i}(z: u32) -> {ty} {{\n{body}\n}}\n"
            f"@compute @workgroup_size(128, 1, 1)\n"
            f"fn {ep}(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n"
            "  let z: u32 = (wg_id.y * params.u1 + wg_id.x) * 128u + lid.x;\n"
            "  if (z >= params.u0) { return; }\n"
            f"{store_code}\n"
            "}\n"
        )
        dispatches.append(
            {
                "kind": "elementwise",
                "module": "main",
                "entry_point": ep,
                "step": i,
                "total": _sym_dim_json(total_dim, sym_ids),
                "workgroup_size": 128,
            }
        )

    # 3e. Copy any public outputs backed by weights_arena / virtual / uniform steps
    #     into their allocated work_arena output slots.
    for step_idx, out_slot in output_copy_slots.items():
        total_dim = _sym_product(sym_shapes[step_idx])
        if total_dim.is_static and total_dim.factor == 0:
            continue
        dt = plan.steps[step_idx].node.spec.dtype
        out_meta_idx = n_syms + out_slot
        main_read_roots.append(step_idx)
        if dt == "float64":
            store_code = (
                f"  let out_v: vec2<f32> = read_{step_idx}(z);\n"
                f"  let w: u32 = slot_meta[{out_meta_idx}u] + z * 2u;\n"
                "  work_arena[w] = bitcast<u32>(out_v.x);\n"
                "  work_arena[w + 1u] = bitcast<u32>(out_v.y);"
            )
        elif dt == "float32":
            store_code = (
                f"  let out_v: f32 = read_{step_idx}(z);\n"
                f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(out_v);"
            )
        elif dt == "int64":
            store_code = (
                f"  let out_v: i32 = read_{step_idx}(z);\n"
                f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(out_v);"
            )
        else:
            store_code = (
                f"  let out_v: u32 = read_{step_idx}(z);\n"
                f"  work_arena[slot_meta[{out_meta_idx}u] + z] = out_v;"
            )
        ep = f"gqc_out_copy_{step_idx}"
        main_step_kernels.append(
            f"@compute @workgroup_size(128, 1, 1)\n"
            f"fn {ep}(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n"
            "  let z: u32 = (wg_id.y * params.u1 + wg_id.x) * 128u + lid.x;\n"
            "  if (z >= params.u0) { return; }\n"
            f"{store_code}\n"
            "}\n"
        )
        dispatches.append(
            {
                "kind": "elementwise",
                "module": "main",
                "entry_point": ep,
                "step": step_idx,
                "total": _sym_dim_json(total_dim, sym_ids),
                "workgroup_size": 128,
            }
        )

    # 4. Assemble main & atomic WGSL modules cleanly (<= 3 storage buffers each!).
    main_readers = [
        _emit_step_read_fn(
            plan,
            idx,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            n_syms=n_syms,
            uniform_constants=uniform_constants,
            weight_word_offsets=weight_word_offsets,
            table_word_offsets=table_word_offsets,
            work_slot_id=work_slot_id,
            atomic_mode=False,
        )
        for idx in _collect_reachable_readers(plan, main_read_roots)
    ]
    main_module_parts = [
        f"{WEBGPU_WGSL_MODULE_MARKER} main ===",
        _WGSL_COMMON_HELPERS,
        "@group(0) @binding(0) var<uniform> params: StepParams;",
        "@group(0) @binding(1) var<storage, read> weights_arena: array<u32>;",
        "@group(0) @binding(2) var<storage, read_write> work_arena: array<u32>;",
        "@group(0) @binding(3) var<storage, read> slot_meta: array<u32>;\n",
    ]
    if uses_shared_gemm:
        main_module_parts.append(_WGSL_SHARED_GEMM_F32)
    main_module_parts.extend(main_readers)
    main_module_parts.extend(main_step_kernels)

    wgsl_sections = ["\n".join(main_module_parts)]
    has_atomic_module = bool(atomic_step_kernels)
    if has_atomic_module:
        atomic_readers = [
            _emit_step_read_fn(
                plan,
                idx,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                n_syms=n_syms,
                uniform_constants=uniform_constants,
                weight_word_offsets=weight_word_offsets,
                table_word_offsets=table_word_offsets,
                work_slot_id=work_slot_id,
                atomic_mode=True,
            )
            for idx in _collect_reachable_readers(plan, atomic_read_roots)
        ]
        atomic_module_parts = [
            f"{WEBGPU_WGSL_MODULE_MARKER} atomic ===",
            _WGSL_COMMON_HELPERS,
            "@group(0) @binding(0) var<uniform> params: StepParams;",
            "@group(0) @binding(1) var<storage, read> weights_arena: array<u32>;",
            "@group(0) @binding(2) var<storage, read_write> work_arena_atomic: array<atomic<u32>>;",
            "@group(0) @binding(3) var<storage, read> slot_meta: array<u32>;\n",
            _WGSL_ATOMIC_HELPERS,
        ]
        atomic_module_parts.extend(atomic_readers)
        atomic_module_parts.extend(atomic_step_kernels)
        wgsl_sections.append("\n".join(atomic_module_parts))

    wgsl_source = "\n\n".join(wgsl_sections) + "\n"
    shader_count = (
        (1 if uses_shared_gemm else 0)
        + len(main_step_kernels)
        + len(atomic_step_kernels)
    )
    plan_json: dict[str, typing.Any] = {
        "format": "gqc-webgpu-tensorir-v1",
        "symbols": list(sym_order),
        "trace_extents": dict(trace_extents),
        "weights_arena_words": max(4, weights_word_cursor),
        "weights_blob_bytes": blob_cursor,
        "weights_copies": weights_copies,
        **(
            {"inline_static_copies": inline_static_copies}
            if inline_static_copies
            else {}
        ),
        "work_slots": work_slots,
        "inputs": input_slots,
        "outputs": output_slots,
        "dispatches": dispatches,
        "has_atomic_module": has_atomic_module,
        "shader_count": shader_count,
        "gemm_dispatches": gemm_dispatches,
        "scatter_dispatches": scatter_dispatches,
        "max_storage_buffers": 3,
        "max_workgroup_bytes": 4096 if uses_shared_gemm else 0,
    }
    plan_bytes = (json.dumps(plan_json, indent=2) + "\n").encode("utf-8")
    wgsl_bytes = wgsl_source.encode("utf-8")
    return WebGpuDynamicBundle(
        wgsl_source=wgsl_source,
        plan_json=plan_json,
        wgsl_sha256=hashlib.sha256(wgsl_bytes).hexdigest(),
        plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
    )


def pack_webgpu_dynamic_bundle(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    weight_storage_dtype: str = "float32",
    shared_weights_layout: typing.Mapping[str, typing.Any] | None = None,
    out_dir: str | Path | None = None,
    wgsl_filename: str = "kernels.wgsl",
    plan_filename: str = "webgpu_plan.json",
) -> WebGpuDynamicBundle:
    """Emit WebGPU 1.0 WGSL shaders + plan JSON and optionally write them to ``out_dir``."""
    weights = dict(weight_feeds or {})
    bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=weights.keys(),
        index_target_symbols=index_target_symbols,
        weight_storage_dtype=weight_storage_dtype,
        shared_weights_layout=shared_weights_layout,
    )
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / wgsl_filename).write_text(bundle.wgsl_source, encoding="utf-8")
        (target / plan_filename).write_text(
            json.dumps(bundle.plan_json, indent=2) + "\n", encoding="utf-8"
        )
    return bundle
