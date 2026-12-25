"""MACE equivariant MLIP frontend for GenerativeQC's Array-API AOT compiler.

Loads MACE checkpoints (PyTorch ``ScaleShiftMACE`` ``.model`` files or
pre-extracted pure-NumPy ``.npz`` archives), tabulates each interaction layer's
radial MLP into a C1 Hermite cubic spline, vectorizes the sparse
``SymmetricContraction`` Clebsch-Gordan U-tensors, and traces the complete
equivariant message-passing network through :func:`trace_edge_mlip` into
dynamic ``(N, E)`` TensorIR.

The traced program compiles through the exact same unified TensorIR compiler
shared with DFT (automatically fusing both message-passing layers via
:mod:`generativeqc_compiler.tensor.cuda_dynamic_bilinear_scatter` and lowering
linear / symmetric-contraction matmuls to cuBLAS / Tensor Cores) into a
zero-PyTorch, zero-e3nn standalone CUDA shared library exporting the
``mlip_cuda.h`` C ABI.
"""

from __future__ import annotations

import importlib
import math
import pickle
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

# Periodic-table mapping for MACE atomic numbers (Z = 1..118).
_Z_TO_SYMBOL: dict[int, str] = {
    1: "H",
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    10: "Ne",
    11: "Na",
    12: "Mg",
    13: "Al",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    21: "Sc",
    22: "Ti",
    23: "V",
    24: "Cr",
    25: "Mn",
    26: "Fe",
    27: "Co",
    28: "Ni",
    29: "Cu",
    30: "Zn",
    31: "Ga",
    32: "Ge",
    33: "As",
    34: "Se",
    35: "Br",
    36: "Kr",
    37: "Rb",
    38: "Sr",
    39: "Y",
    40: "Zr",
    41: "Nb",
    42: "Mo",
    43: "Tc",
    44: "Ru",
    45: "Rh",
    46: "Pd",
    47: "Ag",
    48: "Cd",
    49: "In",
    50: "Sn",
    51: "Sb",
    52: "Te",
    53: "I",
    54: "Xe",
    55: "Cs",
    56: "Ba",
    57: "La",
    58: "Ce",
    59: "Pr",
    60: "Nd",
    61: "Pm",
    62: "Sm",
    63: "Eu",
    64: "Gd",
    65: "Tb",
    66: "Dy",
    67: "Ho",
    68: "Er",
    69: "Tm",
    70: "Yb",
    71: "Lu",
    72: "Hf",
    73: "Ta",
    74: "W",
    75: "Re",
    76: "Os",
    77: "Ir",
    78: "Pt",
    79: "Au",
    80: "Hg",
    81: "Tl",
    82: "Pb",
    83: "Bi",
    84: "Po",
    85: "At",
    86: "Rn",
}


@dataclass(frozen=True)
class LoadedMaceModel(MlipModelSpec):
    """Deserialized pure-NumPy MACE model parameters ready for Array-API tracing."""

    weights: dict[str, np.ndarray] = field(default_factory=dict)
    spline_step: float = 0.01
    channels: int = 96
    lmax: int = 3
    scale: float = 1.0
    shift: float = 0.0
    ro1_act_cst: float = 1.6791767923989418


def _e3nn_sh_trace(tr: typing.Any, vec: typing.Any, lmax: int) -> typing.Any:
    """Exact e3nn ``SphericalHarmonics(0e+1o+...+lmax, normalize=True, component)`` in Array API."""
    r2 = tr.sum(vec * vec, axis=-1, keepdims=True)
    inv_r = tr.divide(1.0, tr.sqrt(r2 + 1e-12))
    u = vec * inv_r
    x, y, z = u[:, 0:1], u[:, 1:2], u[:, 2:3]
    x2, y2, z2 = x * x, y * y, z * z
    ur2 = x2 + y2 + z2

    s3 = math.sqrt(3.0)
    cols = [tr.pow(x, 0), s3 * x, s3 * y, s3 * z]
    if lmax >= 2:
        s15 = math.sqrt(15.0)
        s5h = 0.5 * math.sqrt(5.0)
        cols.extend(
            [
                s15 * x * z,
                s15 * x * y,
                s5h * (3.0 * y2 - 1.0),
                s15 * y * z,
                (0.5 * s15) * (z2 - x2),
            ]
        )
    if lmax >= 3:
        s35_8 = math.sqrt(35.0 / 8.0)
        s105 = math.sqrt(105.0)
        s21_8 = math.sqrt(21.0 / 8.0)
        s7h = 0.5 * math.sqrt(7.0)
        s105_4 = math.sqrt(105.0 / 4.0)
        cols.extend(
            [
                s35_8 * x * (3.0 * z2 - x2),
                s105 * x * y * z,
                s21_8 * x * (5.0 * y2 - ur2),
                s7h * y * (5.0 * y2 - 3.0 * ur2),
                s21_8 * z * (5.0 * y2 - ur2),
                s105_4 * y * (z2 - x2),
                s35_8 * z * (z2 - 3.0 * x2),
            ]
        )
    return tr.concat(cols, axis=-1)


def _build_sparse_sc_tables(
    u1: np.ndarray, u2: np.ndarray, u3: np.ndarray
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compress sparse symmetric-contraction U-tensors into canonical pair/triple GEMM tables."""
    n_lm = int(u1.shape[0])
    pair_map: dict[tuple[int, int], int] = {}

    def _pair_id(a: int, b: int) -> int:
        key = (a, b) if a <= b else (b, a)
        if key not in pair_map:
            pair_map[key] = len(pair_map)
        return pair_map[key]

    r2_entries: list[tuple[int, int, float]] = []
    for k in range(u2.shape[2]):
        acc2: dict[tuple[int, int], float] = {}
        for a in range(n_lm):
            for b in range(n_lm):
                v = float(u2[a, b, k])
                if abs(v) > 1e-12:
                    key = (a, b) if a <= b else (b, a)
                    acc2[key] = acc2.get(key, 0.0) + v
        for (a, b), val in sorted(acc2.items()):
            if abs(val) > 1e-12:
                r2_entries.append((k, _pair_id(a, b), val))

    triple_map: dict[tuple[int, int, int], int] = {}
    r3_entries: list[tuple[int, int, float]] = []
    for k in range(u3.shape[3]):
        acc3: dict[tuple[int, int, int], float] = {}
        for a, b, c in np.argwhere(np.abs(u3[:, :, :, k]) > 1e-12):
            v = float(u3[a, b, c, k])
            s_abc = sorted((int(a), int(b), int(c)))
            key = (s_abc[0], s_abc[1], s_abc[2])
            acc3[key] = acc3.get(key, 0.0) + v
        for key, val in sorted(acc3.items()):
            if abs(val) > 1e-12:
                if key not in triple_map:
                    _pair_id(key[0], key[1])
                    triple_map[key] = len(triple_map)
                r3_entries.append((k, triple_map[key], val))

    n_pairs, n_triples = len(pair_map), len(triple_map)
    pair_a = np.zeros(n_pairs, dtype=np.int64)
    pair_b = np.zeros(n_pairs, dtype=np.int64)
    for (a, b), pid in pair_map.items():
        pair_a[pid], pair_b[pid] = a, b
    tri_p = np.zeros(n_triples, dtype=np.int64)
    tri_c = np.zeros(n_triples, dtype=np.int64)
    for (a, b, c), tid in triple_map.items():
        tri_p[tid], tri_c[tid] = pair_map[(a, b)], c

    m1 = u1.astype(np.float64, copy=True)
    m2 = np.zeros((n_pairs, u2.shape[2]), dtype=np.float64)
    for k, pid, val in r2_entries:
        m2[pid, k] = val
    m3 = np.zeros((n_triples, u3.shape[3]), dtype=np.float64)
    for k, tid, val in r3_entries:
        m3[tid, k] = val
    return pair_a, pair_b, tri_p, tri_c, m1, m2, m3


def _eval_sparse_sc(
    tr: typing.Any,
    x_nlc: typing.Any,
    w_nkc: typing.Any,
    tables: tuple[np.ndarray, ...],
    *,
    dtype: str,
    n_atoms: int,
    channels: int,
    n_lm: int,
) -> typing.Any:
    """Evaluate 3-body SymmetricContraction via vectorized sparse pair/triple GEMMs."""
    pair_a, pair_b, tri_p, tri_c, m1, m2, m3 = tables
    x_ncl = tr.permute_dims(x_nlc, (0, 2, 1))
    x_a = tr.take(x_ncl, tr.asarray(pair_a, dtype="int64"), axis=2)
    x_b = tr.take(x_ncl, tr.asarray(pair_b, dtype="int64"), axis=2)
    p_ncp = x_a * x_b
    t_p = tr.take(p_ncp, tr.asarray(tri_p, dtype="int64"), axis=2)
    t_c = tr.take(x_ncl, tr.asarray(tri_c, dtype="int64"), axis=2)
    t_nct = t_p * t_c

    k1, k2, k3 = m1.shape[1], m2.shape[1], m3.shape[1]
    i1 = tr.reshape(
        tr.matmul(
            tr.reshape(x_ncl, (n_atoms * channels, n_lm)),
            tr.asarray(m1.astype(dtype), dtype=dtype),
        ),
        (n_atoms, channels, k1),
    )
    i2 = tr.reshape(
        tr.matmul(
            tr.reshape(p_ncp, (n_atoms * channels, len(pair_a))),
            tr.asarray(m2.astype(dtype), dtype=dtype),
        ),
        (n_atoms, channels, k2),
    )
    i3 = tr.reshape(
        tr.matmul(
            tr.reshape(t_nct, (n_atoms * channels, len(tri_p))),
            tr.asarray(m3.astype(dtype), dtype=dtype),
        ),
        (n_atoms, channels, k3),
    )
    i_nck = tr.concat([i1, i2, i3], axis=2)
    w_nck = tr.permute_dims(w_nkc, (0, 2, 1))
    return tr.sum(i_nck * w_nck, axis=2)


def _fit_hermite_spline_torch(
    fn: typing.Callable[[typing.Any], typing.Any], r_max: float, step: float
) -> np.ndarray:
    """Fit exact C1 Hermite cubic spline coefficients ``(M, W, 4)`` in physical ``dt``."""
    torch = importlib.import_module("torch")
    n_int = max(1, round(r_max / step))
    grid = np.linspace(0.0, r_max, n_int + 1, dtype=np.float64)
    r_t = torch.tensor(grid, dtype=torch.float64, requires_grad=True)
    y_t = fn(r_t)
    _, dy_t = torch.autograd.functional.jvp(fn, (r_t,), (torch.ones_like(r_t),))
    y = y_t.detach().cpu().numpy()
    dy = dy_t.detach().cpu().numpy()
    if not np.all(np.isfinite(y[0])):
        y[0] = fn(torch.tensor([1e-6], dtype=torch.float64)).detach().cpu().numpy()[0]
    if not np.all(np.isfinite(dy[0])):
        r1 = torch.tensor([1e-5], dtype=torch.float64)
        r2 = torch.tensor([2e-5], dtype=torch.float64)
        dy[0] = ((fn(r2) - fn(r1)) / 1e-5).detach().cpu().numpy()[0]
    h = r_max / n_int
    y0, y1 = y[:-1], y[1:]
    d0, d1 = dy[:-1], dy[1:]
    a0 = y0
    a1 = d0
    a2 = (3.0 * (y1 - y0) / (h * h)) - (2.0 * d0 + d1) / h
    a3 = (2.0 * (y0 - y1) / (h * h * h)) + (d0 + d1) / (h * h)
    return np.stack([a0, a1, a2, a3], axis=-1)


def extract_mace_weights_from_torch(
    model_path: str | Path,
    *,
    spline_step: float = 0.01,
    trust_checkpoint: bool = False,
) -> dict[str, np.ndarray]:
    """Extract a PyTorch 2-layer invariant-output ``ScaleShiftMACE`` into pure NumPy arrays."""
    torch = importlib.import_module("torch")
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"MACE model not found: {path}")

    try:
        m = torch.load(str(path), map_location="cpu", weights_only=not trust_checkpoint)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not trust_checkpoint:
            raise RuntimeError(
                f"restricted loading (weights_only=True) failed for MACE checkpoint {path}; "
                "pass trust_checkpoint=True for trusted pickled MACE .model files or "
                "pre-extract to a pure-NumPy .npz archive."
            ) from exc
        raise
    m.eval()

    if len(m.interactions) != 2:
        raise ValueError(
            f"MACE frontend currently supports 2-layer models, got {len(m.interactions)} layers"
        )

    r_max = float(m.r_max)
    z_table = m.atomic_numbers.detach().cpu().numpy().astype(np.int64)
    n_elem = len(z_table)
    eye_e = torch.eye(n_elem, dtype=torch.float64)
    w_emb = m.node_embedding(eye_e).detach().numpy()
    channels = int(w_emb.shape[1])
    eye_c = torch.eye(channels, dtype=torch.float64)

    # Infer lmax from spherical_harmonics output dimension (lmax + 1)^2.
    sh_dim = int(
        m.spherical_harmonics(torch.ones((1, 3), dtype=torch.float64)).shape[-1]
    )
    lmax = round(math.sqrt(sh_dim)) - 1
    if (lmax + 1) ** 2 != sh_dim or lmax not in (1, 2, 3):
        raise ValueError(f"unsupported MACE spherical harmonics dim={sh_dim}")

    l_dims = [2 * l_i + 1 for l_i in range(lmax + 1)]
    l_offs = [channels * sum(l_dims[:l_i]) for l_i in range(lmax + 1)]
    tot_irrep = channels * sh_dim

    atomic_energies = (
        m.atomic_energies_fn.atomic_energies.detach().cpu().numpy().reshape(n_elem)
    )
    scale = float(m.scale_shift.scale.item())
    shift = float(m.scale_shift.shift.item())
    avg_n0 = float(m.interactions[0].avg_num_neighbors)
    avg_n1 = float(m.interactions[1].avg_num_neighbors)

    h0_up_table = m.interactions[0].linear_up(torch.tensor(w_emb)).detach().numpy()
    w_up1 = m.interactions[1].linear_up(eye_c).detach().numpy()

    w_mix0 = np.zeros((n_elem, lmax + 1, channels, channels), dtype=np.float64)
    w_lin1 = np.zeros((lmax + 1, channels, channels), dtype=np.float64)
    for l_idx, (d_m, off) in enumerate(zip(l_dims, l_offs, strict=True)):
        inp = torch.zeros((channels, tot_irrep), dtype=torch.float64)
        for c_i in range(channels):
            inp[c_i, off + c_i * d_m] = 1.0
        lin0_out = m.interactions[0].linear(inp) / avg_n0
        for t_i in range(n_elem):
            na = torch.zeros((channels, n_elem), dtype=torch.float64)
            na[:, t_i] = 1.0
            out_t = m.interactions[0].skip_tp(lin0_out, na).detach().numpy()
            w_mix0[t_i, l_idx] = out_t[:, off : off + channels * d_m : d_m]
        lin1_out = (m.interactions[1].linear(inp) / avg_n1).detach().numpy()
        w_lin1[l_idx] = lin1_out[:, off : off + channels * d_m : d_m]

    w_skip1 = np.zeros((n_elem, channels, channels), dtype=np.float64)
    for t_i in range(n_elem):
        na = torch.zeros((channels, n_elem), dtype=torch.float64)
        na[:, t_i] = 1.0
        w_skip1[t_i] = m.interactions[1].skip_tp(eye_c, na).detach().numpy()

    w_prod0 = m.products[0].linear(eye_c).detach().numpy()
    w_prod1 = m.products[1].linear(eye_c).detach().numpy()

    effective_step = r_max / max(1, round(r_max / spline_step))
    out_dict: dict[str, np.ndarray] = {
        "r_max": np.array(r_max, dtype=np.float64),
        "spline_step": np.array(float(effective_step), dtype=np.float64),
        "z_table": z_table,
        "lmax": np.array(lmax, dtype=np.int64),
        "atomic_energies": atomic_energies,
        "scale": np.array(scale, dtype=np.float64),
        "shift": np.array(shift, dtype=np.float64),
        "h0_up_table": h0_up_table,
        "W_mix0": w_mix0,
        "W_prod0": w_prod0,
        "W_up1": w_up1,
        "W_lin1": w_lin1,
        "W_skip1": w_skip1,
        "W_prod1": w_prod1,
    }
    for pi in (0, 1):
        c_mod = m.products[pi].symmetric_contractions.contractions[0]
        out_dict[f"u1_{pi}"] = c_mod.U_matrix_1.detach().numpy()
        out_dict[f"u2_{pi}"] = c_mod.U_matrix_2.detach().numpy()
        out_dict[f"u3_{pi}"] = c_mod.U_matrix_3.detach().numpy()
        out_dict[f"w3_{pi}"] = c_mod.weights_max.detach().numpy()
        out_dict[f"w2_{pi}"] = c_mod.weights[0].detach().numpy()
        out_dict[f"w1_{pi}"] = c_mod.weights[1].detach().numpy()

    out_dict["W_ro0"] = m.readouts[0].linear(eye_c).detach().numpy().reshape(channels)
    w_ro1_1 = m.readouts[1].linear_1(eye_c).detach().numpy()
    ro1_hid = int(w_ro1_1.shape[1])
    out_dict["W_ro1_1"] = w_ro1_1
    out_dict["W_ro1_2"] = (
        m.readouts[1]
        .linear_2(torch.eye(ro1_hid, dtype=torch.float64))
        .detach()
        .numpy()
        .reshape(ro1_hid)
    )
    out_dict["ro1_act_cst"] = np.array(
        float(m.readouts[1].non_linearity.acts[0].cst), dtype=np.float64
    )

    tp_scales = np.zeros(lmax + 1, dtype=np.float64)
    for l_idx, off in enumerate(l_offs):
        h_test = torch.zeros((1, channels), dtype=torch.float64)
        h_test[0, 0] = 1.0
        sh_test = torch.zeros((1, sh_dim), dtype=torch.float64)
        sh_test[0, sum(l_dims[:l_idx])] = 1.0
        w_test = torch.zeros((1, (lmax + 1) * channels), dtype=torch.float64)
        w_test[0, l_idx * channels] = 1.0
        tp_scales[l_idx] = float(
            m.interactions[0].conv_tp(h_test, sh_test, w_test).detach().numpy()[0, off]
        )
    tp_scale_vec = torch.tensor(np.repeat(tp_scales, channels), dtype=torch.float64)

    for inter_idx in (0, 1):
        inter = m.interactions[inter_idx]

        def _rad_fn(r_1d: typing.Any, _inter: typing.Any = inter) -> typing.Any:
            ef, cut = m.radial_embedding(r_1d.unsqueeze(-1), None, None, None)
            w_rad = _inter.conv_tp_weights(ef)
            if cut is not None:
                w_rad = w_rad * cut
            return w_rad * tp_scale_vec

        out_dict[f"spline_r{inter_idx}"] = _fit_hermite_spline_torch(
            _rad_fn, r_max, spline_step
        )
    return out_dict


def load_mace_model(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    spline_step: float = 0.01,
    trust_checkpoint: bool = False,
) -> LoadedMaceModel:
    """Load a MACE model from a pure-NumPy ``.npz`` archive or PyTorch ``.model`` file."""
    path = Path(source)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as raw:
            weights = {k: np.array(raw[k]) for k in raw.files}
    else:
        weights = extract_mace_weights_from_torch(
            path, spline_step=spline_step, trust_checkpoint=trust_checkpoint
        )

    full_syms = tuple(_Z_TO_SYMBOL[int(z)] for z in weights["z_table"].tolist())
    active_syms = tuple(species) if species is not None else full_syms
    sel_idx = np.array([full_syms.index(s) for s in active_syms], dtype=np.int64)

    # Subset species-indexed parameter tables to active species.
    subset = dict(weights)
    for k in (
        "atomic_energies",
        "h0_up_table",
        "W_mix0",
        "W_skip1",
        "w1_0",
        "w2_0",
        "w3_0",
        "w1_1",
        "w2_1",
        "w3_1",
    ):
        subset[k] = np.ascontiguousarray(weights[k][sel_idx])

    channels = int(subset["h0_up_table"].shape[1])
    lmax = (
        int(subset["lmax"]) if "lmax" in subset else int(subset["W_mix0"].shape[1]) - 1
    )
    r_max = float(subset["r_max"])
    sp_step = float(subset["spline_step"])
    scale = float(subset["scale"])
    shift = float(subset.get("shift", 0.0))
    ro1_cst = float(subset["ro1_act_cst"])

    return LoadedMaceModel(
        architecture=f"mace_l{lmax}_c{channels}",
        type_map=active_syms,
        rcut=r_max,
        training_level="MACE equivariant GNN",
        weights=subset,
        spline_step=sp_step,
        channels=channels,
        lmax=lmax,
        scale=scale,
        shift=shift,
        ro1_act_cst=ro1_cst,
    )


def trace_mace_model(
    loaded: LoadedMaceModel,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a loaded MACE model through pure Array API into dynamic ``(N, E)`` TensorIR."""
    d = loaded.weights
    n_sp = len(loaded.type_map)
    channels = loaded.channels
    lmax = loaded.lmax
    n_l = lmax + 1
    l_dims = tuple(2 * l_i + 1 for l_i in range(n_l))
    n_lm = sum(l_dims)
    l_idx_arr = np.array(
        [l_i for l_i, d_m in enumerate(l_dims) for _ in range(d_m)], dtype=np.int64
    )
    inv_step_exact = Fraction(1) / Fraction(str(loaded.spline_step))

    # Convert physical dt Hermite coeffs to normalized interval coordinate u_frac in [0, 1).
    h_scale = np.array(
        [1.0, loaded.spline_step, loaded.spline_step**2, loaded.spline_step**3],
        dtype=np.float64,
    )
    spline_r0_np = (d["spline_r0"] * h_scale[None, None, :]).astype(edge_dtype)
    spline_r1_np = (d["spline_r1"] * h_scale[None, None, :]).astype(edge_dtype)
    w_sc0_np = np.concatenate([d["w1_0"], d["w2_0"], d["w3_0"]], axis=1).astype(
        edge_dtype
    )
    w_sc1_np = np.concatenate([d["w1_1"], d["w2_1"], d["w3_1"]], axis=1).astype(
        edge_dtype
    )
    t_sc0 = _build_sparse_sc_tables(d["u1_0"], d["u2_0"], d["u3_0"])
    t_sc1 = _build_sparse_sc_tables(d["u1_1"], d["u2_1"], d["u3_1"])

    atomic_energies_np = (d["atomic_energies"] + loaded.shift).astype(edge_dtype)
    h0_up_np = d["h0_up_table"].astype(edge_dtype)
    w_mix0_np = d["W_mix0"].astype(edge_dtype)
    w_prod0_np = d["W_prod0"].astype(edge_dtype)
    w_ro0_np = (d["W_ro0"] * loaded.scale).astype(edge_dtype)
    w_up1_np = d["W_up1"].astype(edge_dtype)
    w_lin1_np = d["W_lin1"].astype(edge_dtype)
    w_skip1_np = d["W_skip1"].astype(edge_dtype)
    w_prod1_np = d["W_prod1"].astype(edge_dtype)
    w_ro1_1_np = d["W_ro1_1"].astype(edge_dtype)
    w_ro1_2_np = (d["W_ro1_2"] * loaded.scale).astype(edge_dtype)
    ro1_cst = loaded.ro1_act_cst

    def _mace_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        # MACE convention: vector = r_dst - r_src = -edge_vec.
        mace_vec = tr.negative(g.edge_vec)
        r = tr.sqrt(tr.sum(mace_vec * mace_vec, axis=-1) + 1e-12)
        sh = _e3nn_sh_trace(tr, mace_vec, lmax)
        l_idx_t = tr.asarray(l_idx_arr, dtype="int64")

        # Interaction layer 0 (fused automatically by BilinearSplineScatter).
        r0 = tr.reshape(
            tr.cubic_spline_1d(
                r,
                tr.asarray(spline_r0_np, dtype=edge_dtype),
                lower=0,
                inv_step=inv_step_exact,
            ),
            (n_e, n_l, channels),
        )
        h0_src = tr.take(tr.asarray(h0_up_np, dtype=edge_dtype), g.src_type_e, axis=0)
        msg0 = (
            tr.take(r0, l_idx_t, axis=1)
            * tr.reshape(h0_src, (n_e, 1, channels))
            * tr.reshape(sh, (n_e, n_lm, 1))
        )
        acc0 = tr.scatter_add(
            tr.zeros((n_a, n_lm, channels), dtype=edge_dtype), g.dst_idx, msg0, axis=0
        )

        sp_oh = tr.take(
            tr.asarray(np.eye(n_sp, dtype=edge_dtype), dtype=edge_dtype),
            g.dst_type,
            axis=0,
        )
        a0_parts = []
        m_off = 0
        for l_idx, d_m in enumerate(l_dims):
            if n_sp <= 4:
                acc_2d = tr.reshape(
                    acc0[:, m_off : m_off + d_m, :], (n_a * d_m, channels)
                )
                out_l = None
                for sp_i in range(n_sp):
                    cand = tr.reshape(
                        tr.matmul(
                            acc_2d, tr.asarray(w_mix0_np[sp_i, l_idx], dtype=edge_dtype)
                        ),
                        (n_a, d_m, channels),
                    )
                    term = cand * tr.reshape(sp_oh[:, sp_i : sp_i + 1], (n_a, 1, 1))
                    out_l = term if out_l is None else (out_l + term)
                a0_parts.append(out_l)
            else:
                w_l = tr.take(
                    tr.asarray(w_mix0_np[:, l_idx, :, :], dtype=edge_dtype),
                    g.dst_type,
                    axis=0,
                )
                a0_parts.append(tr.matmul(acc0[:, m_off : m_off + d_m, :], w_l))
            m_off += d_m
        a0 = tr.concat(a0_parts, axis=1)

        w_sc0 = tr.take(tr.asarray(w_sc0_np, dtype=edge_dtype), g.dst_type, axis=0)
        h1 = tr.matmul(
            _eval_sparse_sc(
                tr,
                a0,
                w_sc0,
                t_sc0,
                dtype=edge_dtype,
                n_atoms=n_a,
                channels=channels,
                n_lm=n_lm,
            ),
            tr.asarray(w_prod0_np, dtype=edge_dtype),
        )
        e0_ro = tr.sum(h1 * tr.asarray(w_ro0_np, dtype=edge_dtype), axis=-1)

        if n_sp <= 4:
            sc1 = None
            for sp_i in range(n_sp):
                cand = tr.matmul(h1, tr.asarray(w_skip1_np[sp_i], dtype=edge_dtype))
                term = cand * sp_oh[:, sp_i : sp_i + 1]
                sc1 = term if sc1 is None else (sc1 + term)
        else:
            w_sk1 = tr.take(
                tr.asarray(w_skip1_np, dtype=edge_dtype), g.dst_type, axis=0
            )
            sc1 = tr.reshape(
                tr.matmul(tr.reshape(h1, (n_a, 1, channels)), w_sk1), (n_a, channels)
            )

        # Interaction layer 1 (fused automatically by BilinearSplineScatter).
        h1_up = tr.matmul(h1, tr.asarray(w_up1_np, dtype=edge_dtype))
        assert g.src_idx is not None
        h1_src = tr.take(h1_up, g.src_idx, axis=0)
        r1 = tr.reshape(
            tr.cubic_spline_1d(
                r,
                tr.asarray(spline_r1_np, dtype=edge_dtype),
                lower=0,
                inv_step=inv_step_exact,
            ),
            (n_e, n_l, channels),
        )
        msg1 = (
            tr.take(r1, l_idx_t, axis=1)
            * tr.reshape(h1_src, (n_e, 1, channels))
            * tr.reshape(sh, (n_e, n_lm, 1))
        )
        acc1 = tr.scatter_add(
            tr.zeros((n_a, n_lm, channels), dtype=edge_dtype), g.dst_idx, msg1, axis=0
        )

        a1_parts = []
        m_off = 0
        for l_idx, d_m in enumerate(l_dims):
            acc_2d = tr.reshape(acc1[:, m_off : m_off + d_m, :], (n_a * d_m, channels))
            a1_parts.append(
                tr.reshape(
                    tr.matmul(acc_2d, tr.asarray(w_lin1_np[l_idx], dtype=edge_dtype)),
                    (n_a, d_m, channels),
                )
            )
            m_off += d_m
        a1 = tr.concat(a1_parts, axis=1)

        w_sc1 = tr.take(tr.asarray(w_sc1_np, dtype=edge_dtype), g.dst_type, axis=0)
        h2 = (
            tr.matmul(
                _eval_sparse_sc(
                    tr,
                    a1,
                    w_sc1,
                    t_sc1,
                    dtype=edge_dtype,
                    n_atoms=n_a,
                    channels=channels,
                    n_lm=n_lm,
                ),
                tr.asarray(w_prod1_np, dtype=edge_dtype),
            )
            + sc1
        )

        # Overflow-free smooth SiLU readout without conditional branching.
        z1 = tr.matmul(h2, tr.asarray(w_ro1_1_np, dtype=edge_dtype))
        sig = 0.5 * (1.0 + tr.tanh(0.5 * z1))
        e1_ro = tr.sum(
            (z1 * sig * ro1_cst) * tr.asarray(w_ro1_2_np, dtype=edge_dtype), axis=-1
        )
        e_ref = tr.take(
            tr.asarray(atomic_energies_np, dtype=edge_dtype), g.dst_type, axis=0
        )
        e_atom = e_ref + e0_ro + e1_ro
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        _mace_energy_fn,
        rcut=loaded.rcut,
        species=loaded.type_map,
        architecture=loaded.architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=True,
        training_level=loaded.training_level,
    )


def _load_and_trace_mace(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    spline_step: float = 0.01,
    trust_checkpoint: bool = False,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    loaded = load_mace_model(
        source,
        species=species,
        spline_step=spline_step,
        trust_checkpoint=trust_checkpoint,
    )
    return trace_mace_model(
        loaded,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


register_mlip_frontend("mace", _load_and_trace_mace)
