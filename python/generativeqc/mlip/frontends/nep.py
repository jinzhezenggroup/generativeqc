"""NeuroEvolution Potential (GPUMD NEP4) frontend for GenerativeQC's Array-API compiler.

Parses GPUMD ``format_version 1`` ``nep.txt`` model files in pure Python/NumPy
(zero PyTorch or GPUMD dependency), analytically tabulates the Chebyshev radial
and angular basis contractions plus optional ZBL short-range repulsion into a
shifted-grid 1D C1 Hermite cubic spline, and traces the complete NEP descriptor
(3-body ``L_max <= 4``, optional 4-body ``q_222``, optional 5-body ``q_1111``)
and 1-hidden-layer ``tanh`` ANN through :func:`trace_edge_mlip` into dynamic
``(N, E)`` TensorIR.

Because all radial descriptors, optional ZBL pair energy, and 24 angular
spherical-harmonic moments are accumulated in a single pass through
:mod:`generativeqc_compiler.tensor.cuda_dynamic_bilinear_scatter`, the compiled
CUDA ``.so`` avoids redundant per-channel neighbor loops and Chebyshev
evaluations at runtime.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    register_mlip_frontend,
    trace_edge_mlip,
)

if typing.TYPE_CHECKING:
    from ..array_api_trace import TracedMlipProgram

_SYM_TO_Z: dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Ac": 89,
    "Th": 90,
    "Pa": 91,
    "U": 92,
    "Np": 93,
    "Pu": 94,
}

# Exact GPUMD nep_utilities.cuh normalization constants for L = 1..4, q_222, and q_1111.
_C3B = np.array(
    [
        0.238732414637843,
        0.119366207318922,
        0.119366207318922,
        0.099471839432435,
        0.596831036594608,
        0.596831036594608,
        0.149207759148652,
        0.149207759148652,
        0.139260575205408,
        0.104445431404056,
        0.104445431404056,
        1.044454314040563,
        1.044454314040563,
        0.174075719006761,
        0.174075719006761,
        0.011190581936149,
        0.223811638722978,
        0.223811638722978,
        0.111905819361489,
        0.111905819361489,
        1.566681471060845,
        1.566681471060845,
        0.195835183882606,
        0.195835183882606,
    ],
    dtype=np.float64,
)
_C4B = np.array(
    [
        -0.007499480826664,
        -0.134990654879954,
        0.067495327439977,
        0.404971964639861,
        -0.809943929279723,
    ],
    dtype=np.float64,
)
_C5B = np.array(
    [0.026596810706114, 0.053193621412227, 0.026596810706114], dtype=np.float64
)


@dataclass(frozen=True)
class LoadedNepModel(MlipModelSpec):
    """Deserialized pure-NumPy NEP4 model parameters ready for Array-API tracing."""

    spline_packed: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0, 4), dtype=np.float64)
    )
    w0: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0, 0), dtype=np.float64)
    )
    b0: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    w1: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    e_ref: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    q_scaler: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    n_max_radial: int = 0
    n_max_angular: int = 0
    l_max: int = 4
    has_q_222: bool = False
    has_q_1111: bool = False
    has_zbl: bool = False
    channels: int = 0
    spline_step: float = 0.01
    r_stride: float = 0.0


def _eval_nep_radial_and_deriv(
    r: np.ndarray, rc: float, basis_size: int, coeffs_nk: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact GPUMD Chebyshev radial basis ``g_n(r)`` and ``dg_n/dr``."""
    rcinv = 1.0 / rc
    inside = r < rc
    u = np.minimum(r * rcinv, 1.0)
    fc = np.where(inside, 0.5 * np.cos(math.pi * u) + 0.5, 0.0)
    fcp = np.where(inside, -0.5 * math.pi * np.sin(math.pi * u) * rcinv, 0.0)

    dm1 = u - 1.0
    x = 2.0 * dm1 * dm1 - 1.0
    dx_dr = 4.0 * dm1 * rcinv

    k_pts = len(r)
    fn = np.zeros((k_pts, basis_size + 1), dtype=np.float64)
    fnp = np.zeros((k_pts, basis_size + 1), dtype=np.float64)
    fn[:, 0] = fc
    fnp[:, 0] = fcp
    if basis_size >= 1:
        fn[:, 1] = 0.5 * (x + 1.0) * fc
        fnp[:, 1] = 0.5 * dx_dr * fc + 0.5 * (x + 1.0) * fcp
    t_m2 = np.ones(k_pts, dtype=np.float64)
    t_m1 = x.copy()
    u_m2 = np.ones(k_pts, dtype=np.float64)
    u_m1 = 2.0 * x
    for m_i in range(2, basis_size + 1):
        t_cur = 2.0 * x * t_m1 - t_m2
        t_m2, t_m1 = t_m1, t_cur
        dt_dx = m_i * u_m1
        u_cur = 2.0 * x * u_m1 - u_m2
        u_m2, u_m1 = u_m1, u_cur
        val = 0.5 * (t_cur + 1.0)
        fn[:, m_i] = val * fc
        fnp[:, m_i] = (0.5 * dt_dx * dx_dr) * fc + val * fcp
    return fn @ coeffs_nk.T, fnp @ coeffs_nk.T


def _eval_zbl_half_and_deriv(
    r: np.ndarray, zi: int, zj: int, rc_in: float, rc_out: float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact GPUMD half-ZBL pair potential ``0.5 * V_zbl(r)`` and derivative."""
    k_c_sp = 14.399645
    zizj = k_c_sp * zi * zj
    a_inv = (zi**0.23 + zj**0.23) * 2.134563
    r_safe = np.maximum(r, 1e-4)
    x = r_safe * a_inv
    zbl_terms = (
        (0.18175, 3.1998),
        (0.50986, 0.94229),
        (0.28022, 0.4029),
        (0.02817, 0.20162),
    )
    phi = np.zeros_like(r_safe)
    phip = np.zeros_like(r_safe)
    for a_k, b_k in zbl_terms:
        t = a_k * np.exp(-b_k * x)
        phi += t
        phip -= b_k * t
    f = zizj * phi / r_safe
    fp = zizj * (phip * a_inv / r_safe - phi / (r_safe * r_safe))

    fc = np.ones_like(r_safe)
    fcp = np.zeros_like(r_safe)
    mid = (r_safe >= rc_in) & (r_safe < rc_out)
    pi_f = math.pi / max(rc_out - rc_in, 1e-12)
    fc = np.where(mid, 0.5 * np.cos(pi_f * (r_safe - rc_in)) + 0.5, fc)
    fcp = np.where(mid, -0.5 * pi_f * np.sin(pi_f * (r_safe - rc_in)), fcp)
    fc = np.where(r_safe >= rc_out, 0.0, fc)
    fcp = np.where(r_safe >= rc_out, 0.0, fcp)
    return 0.5 * f * fc, 0.5 * (fp * fc + f * fcp)


def _nep_harmonics_lmax4_trace(tr: typing.Any, edge_vec: typing.Any) -> typing.Any:
    """Exact GPUMD ``accumulate_s`` basis ``[1, s_0..s_23]`` for ``L_max = 4``."""
    r2 = tr.sum(edge_vec * edge_vec, axis=-1, keepdims=True)
    inv_r = tr.divide(1.0, tr.sqrt(r2 + 1e-12))
    u = edge_vec * inv_r
    x, y, z = u[:, 0:1], u[:, 1:2], u[:, 2:3]
    z2 = z * z
    z3 = z2 * z
    z4 = z2 * z2
    re1, im1 = x, y
    re2, im2 = x * x - y * y, 2.0 * x * y
    re3, im3 = re2 * x - im2 * y, re2 * y + im2 * x
    re4, im4 = re3 * x - im3 * y, re3 * y + im3 * x
    one = tr.pow(x, 0)
    s1 = [z, re1, im1]
    s2 = [3.0 * z2 - 1.0, z * re1, z * im1, re2, im2]
    f31 = 5.0 * z2 - 1.0
    s3 = [5.0 * z3 - 3.0 * z, f31 * re1, f31 * im1, z * re2, z * im2, re3, im3]
    f41 = 7.0 * z3 - 3.0 * z
    f42 = 7.0 * z2 - 1.0
    s4 = [
        35.0 * z4 - 30.0 * z2 + 3.0,
        f41 * re1,
        f41 * im1,
        f42 * re2,
        f42 * im2,
        z * re3,
        z * im3,
        re4,
        im4,
    ]
    return tr.concat([one, *s1, *s2, *s3, *s4], axis=-1)


def load_nep_model(
    nep_path: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    spline_step: float = 0.01,
) -> LoadedNepModel:
    """Parse a GPUMD ``format_version 1`` ``nep.txt`` potential into pure NumPy arrays."""
    path = Path(nep_path)
    if not path.is_file():
        raise FileNotFoundError(f"NEP potential file not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    first = lines[0].split()
    if len(first) < 3 or first[0].lower() != "nep":
        raise ValueError(f"unsupported NEP header line in {path}: {lines[0]!r}")
    n_types = int(first[1])
    full_elems = tuple(first[2 : 2 + n_types])
    if len(full_elems) != n_types:
        raise ValueError(f"expected {n_types} element symbols in {path}")

    rc_radial = np.zeros(n_types, dtype=np.float64)
    rc_angular = np.zeros(n_types, dtype=np.float64)
    nr = na = br = ba = lmax = h_neu = 0
    has_q_222 = has_q_1111 = False
    zbl_cfg: tuple[float, ...] | None = None
    e_ref_full = np.zeros(n_types, dtype=np.float64)
    blocks: dict[str, np.ndarray] = {}

    idx = 1
    while idx < len(lines):
        raw = lines[idx].split("#", 1)[0].strip()
        idx += 1
        if not raw:
            continue
        toks = raw.split()
        if toks[0] == "@":
            bname = toks[1].lower()
            count = int(toks[2])
            vals: list[float] = []
            while len(vals) < count:
                row = lines[idx].split("#", 1)[0].strip()
                idx += 1
                if row:
                    vals.extend(float(v) for v in row.split())
            blocks[bname] = np.array(vals[:count], dtype=np.float64)
            continue
        key = toks[0].lower()
        if key == "model" and toks[1].lower() != "nep":
            raise ValueError(f"NEP frontend supports 'model nep', got {toks[1]!r}")
        if key == "smooth_cutoff" and int(toks[1]) != 1:
            raise ValueError(
                f"NEP frontend currently supports smooth_cutoff=1, got {toks[1]}"
            )
        if key == "cutoff":
            nums = [float(v) for v in toks[1:]]
            if len(nums) == 4:
                rc_radial[:] = nums[0]
                rc_angular[:] = nums[1]
            elif len(nums) == 2 * n_types + 2:
                rc_radial[:] = nums[0 : 2 * n_types : 2]
                rc_angular[:] = nums[1 : 2 * n_types : 2]
            else:
                raise ValueError(
                    f"unexpected cutoff token count ({len(nums)}) in {path}"
                )
        elif key == "n_max":
            nr, na = int(toks[1]), int(toks[2])
        elif key == "basis_size":
            br, ba = int(toks[1]), int(toks[2])
        elif key == "l_max":
            lt = [int(v) for v in toks[1:]]
            while len(lt) < 7:
                lt.append(0)
            lmax = lt[0]
            if lmax != 4 or any(v != 0 for v in lt[3:]):
                raise ValueError(
                    f"NEP frontend currently supports L_max=4 with optional q_222/q_1111, got l_max={lt}"
                )
            has_q_222 = lt[1] > 0
            has_q_1111 = lt[2] > 0
        elif key == "ann":
            h_neu = int(toks[1])
        elif key == "energy_reference":
            e_ref_full = np.array([float(v) for v in toks[1:]], dtype=np.float64)
        elif key == "zbl":
            zbl_cfg = tuple(float(v) for v in toks[1:])
            if len(zbl_cfg) != 2 or zbl_cfg[1] <= 0.0:
                raise ValueError(
                    f"only universal 2-arg ZBL is supported, got zbl={zbl_cfg}"
                )

    n_opt = int(has_q_222) + int(has_q_1111)
    dim = (nr + 1) + (na + 1) * (lmax + n_opt)
    params = blocks["parameters"]
    q_scaler = blocks["q_scaler"]
    if len(q_scaler) != dim:
        raise ValueError(f"q_scaler length {len(q_scaler)} != descriptor dim {dim}")

    w0_full = np.zeros((n_types, h_neu, dim), dtype=np.float64)
    b0_full = np.zeros((n_types, h_neu), dtype=np.float64)
    w1_full = np.zeros((n_types, h_neu), dtype=np.float64)
    cur = 0
    for t_i in range(n_types):
        w0_full[t_i] = params[cur : cur + h_neu * dim].reshape(h_neu, dim)
        cur += h_neu * dim
        b0_full[t_i] = params[cur : cur + h_neu]
        cur += h_neu
        w1_full[t_i] = params[cur : cur + h_neu]
        cur += h_neu
    b_global = float(params[cur])
    cur += 1

    n_c_rad = n_types * n_types * (nr + 1) * (br + 1)
    n_c_ang = n_types * n_types * (na + 1) * (ba + 1)
    c_rad = params[cur : cur + n_c_rad].reshape(n_types, n_types, nr + 1, br + 1)
    cur += n_c_rad
    c_ang = params[cur : cur + n_c_ang].reshape(n_types, n_types, na + 1, ba + 1)
    cur += n_c_ang
    if cur != len(params):
        raise ValueError(
            f"NEP parameter block mismatch: parsed {cur}, expected {len(params)}"
        )

    act_elems = tuple(species) if species is not None else full_elems
    sel_idx = [full_elems.index(s) for s in act_elems]
    has_zbl = zbl_cfg is not None
    rc_max = float(
        max(
            np.max(rc_radial[sel_idx]),
            np.max(rc_angular[sel_idx]),
            zbl_cfg[1] if zbl_cfg is not None else 0.0,
        )
    )

    channels = max(nr + 1 + (1 if has_zbl else 0), na + 1)
    n_int_pair = math.ceil(rc_max / spline_step) + 2
    r_stride = n_int_pair * spline_step
    grid = np.linspace(0.0, r_stride, n_int_pair + 1, dtype=np.float64)

    pair_splines: list[np.ndarray] = []
    for ti_l, ti_g in enumerate(sel_idx):
        for tj_l, tj_g in enumerate(sel_idx):
            rc_r = 0.5 * (rc_radial[ti_g] + rc_radial[tj_g])
            rc_a = 0.5 * (rc_angular[ti_g] + rc_angular[tj_g])
            gr, dgr = _eval_nep_radial_and_deriv(grid, rc_r, br, c_rad[ti_g, tj_g])
            ga, dga = _eval_nep_radial_and_deriv(grid, rc_a, ba, c_ang[ti_g, tj_g])
            y = np.zeros((len(grid), 2 * channels), dtype=np.float64)
            dy = np.zeros((len(grid), 2 * channels), dtype=np.float64)
            y[:, : nr + 1] = gr
            dy[:, : nr + 1] = dgr
            if has_zbl and zbl_cfg is not None:
                vz, dvz = _eval_zbl_half_and_deriv(
                    grid,
                    _SYM_TO_Z[act_elems[ti_l]],
                    _SYM_TO_Z[act_elems[tj_l]],
                    zbl_cfg[0],
                    zbl_cfg[1],
                )
                y[:, nr + 1] = vz
                dy[:, nr + 1] = dvz
                y[0, nr + 1] = y[1, nr + 1]
                dy[0, nr + 1] = 0.0
            y[:, channels : channels + na + 1] = ga
            dy[:, channels : channels + na + 1] = dga
            y0, y1 = y[:-1], y[1:]
            d0, d1 = dy[:-1] * spline_step, dy[1:] * spline_step
            a0, a1 = y0, d0
            a2 = 3.0 * (y1 - y0) - (2.0 * d0 + d1)
            a3 = 2.0 * (y0 - y1) + (d0 + d1)
            pair_splines.append(np.stack([a0, a1, a2, a3], axis=-1))

    return LoadedNepModel(
        architecture="nep4",
        type_map=act_elems,
        rcut=rc_max,
        training_level=f"NEP4 ({path.name})",
        spline_packed=np.ascontiguousarray(np.concatenate(pair_splines, axis=0)),
        w0=np.ascontiguousarray(np.transpose(w0_full[sel_idx], (0, 2, 1))),
        b0=np.ascontiguousarray(-b0_full[sel_idx]),
        w1=np.ascontiguousarray(w1_full[sel_idx]),
        e_ref=np.ascontiguousarray(e_ref_full[sel_idx] - b_global),
        q_scaler=np.ascontiguousarray(q_scaler),
        n_max_radial=nr,
        n_max_angular=na,
        l_max=lmax,
        has_q_222=has_q_222,
        has_q_1111=has_q_1111,
        has_zbl=has_zbl,
        channels=channels,
        spline_step=spline_step,
        r_stride=r_stride,
    )


def trace_nep_model(
    loaded: LoadedNepModel,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a loaded NEP4 model through pure Array API into dynamic ``(N, E)`` TensorIR."""
    nt = len(loaded.type_map)
    nr, na, channels = loaded.n_max_radial, loaded.n_max_angular, loaded.channels
    inv_step_exact = Fraction(1) / Fraction(str(loaded.spline_step))

    spline_packed_np = loaded.spline_packed.astype(edge_dtype)
    off_d_np = (np.arange(nt, dtype=np.float64) * (nt * loaded.r_stride)).astype(
        edge_dtype
    )
    off_s_np = (np.arange(nt, dtype=np.float64) * loaded.r_stride).astype(edge_dtype)
    l_map_nep = np.array([0] + [1] * 24, dtype=np.int64)

    w0_np = loaded.w0.astype(edge_dtype)
    b0_np = loaded.b0.astype(edge_dtype)
    w1_np = loaded.w1.astype(edge_dtype)
    e_ref_np = loaded.e_ref.astype(edge_dtype)
    q_scaler_np = loaded.q_scaler.astype(edge_dtype)

    c3b_w = np.zeros((4, 24), dtype=np.float64)
    for l_i, deg in enumerate((1, 2, 3, 4)):
        st_i = deg * deg - 1
        c3b_w[l_i, st_i] = _C3B[st_i]
        for k_i in range(1, 2 * deg + 1):
            c3b_w[l_i, st_i + k_i] = 2.0 * _C3B[st_i + k_i]
    c3b_w_np = c3b_w.T.astype(edge_dtype)

    def _nep_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        r_pair = (
            r
            + tr.take(tr.asarray(off_d_np, dtype=edge_dtype), g.dst_type_e, axis=0)
            + tr.take(tr.asarray(off_s_np, dtype=edge_dtype), g.src_type_e, axis=0)
        )
        rad = tr.reshape(
            tr.cubic_spline_1d(
                r_pair,
                tr.asarray(spline_packed_np, dtype=edge_dtype),
                lower=0,
                inv_step=inv_step_exact,
            ),
            (n_e, 2, channels),
        )
        rad25 = tr.take(rad, tr.asarray(l_map_nep, dtype="int64"), axis=1)
        b25 = _nep_harmonics_lmax4_trace(tr, g.edge_vec)
        acc = tr.scatter_add(
            tr.zeros((n_a, 25, channels), dtype=edge_dtype),
            g.dst_idx,
            rad25 * tr.reshape(b25, (n_e, 25, 1)),
            axis=0,
        )

        q_rad = acc[:, 0, : nr + 1]
        e_zbl = acc[:, 0, nr + 1] if loaded.has_zbl else None

        s = tr.permute_dims(acc[:, 1:, : na + 1], (0, 2, 1))
        q3 = tr.reshape(
            tr.permute_dims(
                tr.matmul(s * s, tr.asarray(c3b_w_np, dtype=edge_dtype)), (0, 2, 1)
            ),
            (n_a, 4 * (na + 1)),
        )
        q_parts = [q_rad, q3]
        if loaded.has_q_222:
            s3, s4, s5, s6, s7 = (
                s[:, :, 3],
                s[:, :, 4],
                s[:, :, 5],
                s[:, :, 6],
                s[:, :, 7],
            )
            q4 = (
                float(_C4B[0]) * (s3 * s3 * s3)
                + float(_C4B[1]) * s3 * (s4 * s4 + s5 * s5)
                + float(_C4B[2]) * s3 * (s6 * s6 + s7 * s7)
                + float(_C4B[3]) * s6 * (s5 * s5 - s4 * s4)
                + float(_C4B[4]) * (s4 * s5 * s7)
            )
            q_parts.append(q4)
        if loaded.has_q_1111:
            s0, s1, s2 = s[:, :, 0], s[:, :, 1], s[:, :, 2]
            s0_sq = s0 * s0
            s12_sq = s1 * s1 + s2 * s2
            q5 = (
                float(_C5B[0]) * (s0_sq * s0_sq)
                + float(_C5B[1]) * (s0_sq * s12_sq)
                + float(_C5B[2]) * (s12_sq * s12_sq)
            )
            q_parts.append(q5)

        q = tr.concat(q_parts, axis=-1) * tr.asarray(q_scaler_np, dtype=edge_dtype)
        if nt == 1:
            h = tr.tanh(
                tr.matmul(q, tr.asarray(w0_np[0], dtype=edge_dtype))
                + tr.asarray(b0_np[0], dtype=edge_dtype)
            )
            e_ann = tr.sum(h * tr.asarray(w1_np[0], dtype=edge_dtype), axis=-1) + float(
                e_ref_np[0]
            )
        else:
            oh_n = tr.take(
                tr.asarray(np.eye(nt, dtype=edge_dtype), dtype=edge_dtype),
                g.dst_type,
                axis=0,
            )
            e_ann = None
            for ti in range(nt):
                h = tr.tanh(
                    tr.matmul(q, tr.asarray(w0_np[ti], dtype=edge_dtype))
                    + tr.asarray(b0_np[ti], dtype=edge_dtype)
                )
                e_ti = tr.sum(
                    h * tr.asarray(w1_np[ti], dtype=edge_dtype), axis=-1
                ) + float(e_ref_np[ti])
                term = e_ti * oh_n[:, ti]
                e_ann = term if e_ann is None else (e_ann + term)
        assert e_ann is not None
        e_atom = (e_ann + e_zbl) if e_zbl is not None else e_ann
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        _nep_energy_fn,
        rcut=loaded.rcut,
        species=loaded.type_map,
        architecture=loaded.architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=False,
        training_level=loaded.training_level,
    )


def _load_and_trace_nep(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    spline_step: float = 0.01,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    loaded = load_nep_model(source, species=species, spline_step=spline_step)
    return trace_nep_model(
        loaded,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


register_mlip_frontend("nep", _load_and_trace_nep)
register_mlip_frontend("nep4", _load_and_trace_nep)
