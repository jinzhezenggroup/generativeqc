"""Classic DeePMD SeA (``se_e2_a``) frontend for GenerativeQC's Array-API compiler.

Loads frozen DeePMD-kit ``se_e2_a`` TorchScript (``.pth``) models or pure-NumPy
parameter dicts, converts the per-pair filter MLP ``G(s(r))`` into a shifted-grid
1D C1 Hermite cubic spline using the exact zero-padding delta formulation, and
traces the complete descriptor + fitting network through :func:`trace_edge_mlip`
into dynamic ``(N, E)`` TensorIR.

Because the shifted-grid pair spline packs all ``(t_i, t_j)`` radial curves into
non-overlapping intervals ``[p * r_stride, p * r_stride + rcut]`` with exact
``d(r_pair)/dr = 1``, the traced descriptor matches
:mod:`generativeqc_compiler.tensor.cuda_dynamic_bilinear_scatter` automatically
with zero ``(E, M, 4)`` global-memory materialization and ``O(1)`` per-edge work
independent of the total number of species.
"""

from __future__ import annotations

import importlib
import json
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


@dataclass(frozen=True)
class LoadedSeaModel(MlipModelSpec):
    """Deserialized DeePMD ``se_e2_a`` model parameters ready for Array-API tracing."""

    spline_packed: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0, 4), dtype=np.float64)
    )
    gr_base: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    fit_nets: tuple[
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None], ...], ...
    ] = ()
    bias_atom_e: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    out_bias: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    out_std: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    m_channels: int = 0
    axis_neuron: int = 0
    spline_step: float = 0.01
    r_stride: float = 0.0


def _eval_mlp_tanh_torch(
    x: typing.Any,
    layers: list[tuple[typing.Any, typing.Any, typing.Any | None]],
) -> typing.Any:
    torch = importlib.import_module("torch")
    h = x
    for idx, (w_mat, b_vec, idt) in enumerate(layers):
        z = torch.tanh(h @ w_mat + b_vec)
        z_scaled = z * idt if idt is not None else z
        if (idx > 0 or idt is not None) and z.shape[-1] == h.shape[-1]:
            h = h + z_scaled
        elif (idx > 0 or idt is not None) and z.shape[-1] == 2 * h.shape[-1]:
            h = torch.cat([h, h], dim=-1) + z_scaled
        else:
            h = z_scaled
    return h


def _fit_hermite_spline_norm_torch(
    fn: typing.Callable[[typing.Any], typing.Any],
    r_end: float,
    step: float,
) -> np.ndarray:
    """Fit exact C1 Hermite cubic spline ``(M, W, 4)`` in normalized ``u_frac in [0, 1)``."""
    torch = importlib.import_module("torch")
    n_int = round(r_end / step)
    grid = np.linspace(0.0, r_end, n_int + 1, dtype=np.float64)
    r_t = torch.tensor(grid, dtype=torch.float64, requires_grad=True)
    y_t = fn(r_t)
    _, dy_t = torch.autograd.functional.jvp(fn, (r_t,), (torch.ones_like(r_t),))
    y = y_t.detach().cpu().numpy()
    dy = dy_t.detach().cpu().numpy()
    if not np.all(np.isfinite(y[0])) or not np.all(np.isfinite(dy[0])):
        y[0] = y[1]
        dy[0] = 0.0
    h = r_end / n_int
    y0, y1 = y[:-1], y[1:]
    d0, d1 = dy[:-1] * h, dy[1:] * h
    a0 = y0
    a1 = d0
    a2 = 3.0 * (y1 - y0) - (2.0 * d0 + d1)
    a3 = 2.0 * (y0 - y1) + (d0 + d1)
    return np.stack([a0, a1, a2, a3], axis=-1)


def load_sea_pth_model(
    pth_path: str | Path,
    *,
    spline_step: float = 0.01,
) -> LoadedSeaModel:
    """Load a frozen DeePMD-kit ``se_e2_a`` TorchScript ``.pth`` model."""
    torch = importlib.import_module("torch")
    path = Path(pth_path)
    if not path.is_file():
        raise FileNotFoundError(f"DeePMD SeA model not found: {path}")

    m = torch.jit.load(str(path), map_location="cpu")
    model_def = json.loads(m.get_model_def_script())
    desc = model_def.get("descriptor", {})
    if str(desc.get("type", "")).lower() != "se_e2_a":
        raise ValueError(
            f"expected DeePMD descriptor type 'se_e2_a', got {desc.get('type')!r}"
        )
    desc_act = str(desc.get("activation_function", "tanh")).lower()
    fit_act = str(
        model_def.get("fitting_net", {}).get("activation_function", "tanh")
    ).lower()
    if desc_act != "tanh" or fit_act != "tanh":
        raise ValueError(
            "se_e2_a frontend currently supports only 'tanh' activations, "
            f"got descriptor={desc_act!r}, fitting_net={fit_act!r}"
        )

    sd = m.state_dict()
    type_map = tuple(str(s) for s in model_def["type_map"])
    ntypes = len(type_map)
    sel = [int(v) for v in desc["sel"]]
    n_sel = sum(sel)
    rcut = float(desc["rcut"])
    rcut_smth = float(desc["rcut_smth"])
    m_ch = int(desc["neuron"][-1])
    axis_neuron = int(desc["axis_neuron"])
    type_one_side = bool(desc.get("type_one_side", True))

    mean_all = sd["atomic_model.descriptor.sea.mean"].detach().cpu().numpy()
    std_all = sd["atomic_model.descriptor.sea.stddev"].detach().cpu().numpy()
    mean_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    std_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    off = 0
    for tj, cnt in enumerate(sel):
        mean_blk[:, tj, :] = mean_all[:, off, :]
        std_blk[:, tj, :] = std_all[:, off, :]
        off += cnt

    n_filter_nets = ntypes if type_one_side else ntypes * ntypes
    filter_nets: list[list[tuple[typing.Any, typing.Any, typing.Any | None]]] = []
    for net_i in range(n_filter_nets):
        layers: list[tuple[typing.Any, typing.Any, typing.Any | None]] = []
        li = 0
        while (
            f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.matrix"
            in sd
        ):
            w_t = (
                sd[
                    f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.matrix"
                ]
                .detach()
                .cpu()
                .to(torch.float64)
            )
            b_t = (
                sd[
                    f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.bias"
                ]
                .detach()
                .cpu()
                .to(torch.float64)
            )
            idt_k = f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.idt"
            idt_t = sd[idt_k].detach().cpu().to(torch.float64) if idt_k in sd else None
            layers.append((w_t, b_t, idt_t))
            li += 1
        filter_nets.append(layers)

    fit_nets_list: list[
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None], ...]
    ] = []
    for ti in range(ntypes):
        layers_np: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        li = 0
        while (
            f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.matrix"
            in sd
        ):
            w_np = (
                sd[
                    f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.matrix"
                ]
                .detach()
                .cpu()
                .numpy()
            )
            b_np = (
                sd[
                    f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.bias"
                ]
                .detach()
                .cpu()
                .numpy()
            )
            idt_k = (
                f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.idt"
            )
            idt_np = sd[idt_k].detach().cpu().numpy() if idt_k in sd else None
            layers_np.append((w_np, b_np, idt_np))
            li += 1
        fit_nets_list.append(tuple(layers_np))

    bias_atom_e = (
        sd["atomic_model.fitting_net.bias_atom_e"]
        .detach()
        .cpu()
        .numpy()
        .reshape(ntypes)
    )
    out_bias = sd["atomic_model.out_bias"].detach().cpu().numpy().reshape(ntypes)
    out_std = sd["atomic_model.out_std"].detach().cpu().numpy().reshape(ntypes)

    n_int_pair = math.ceil(rcut / spline_step) + 2
    r_stride = n_int_pair * spline_step
    gr_base = np.zeros((ntypes, m_ch), dtype=np.float64)

    pair_splines: list[np.ndarray] = []
    for ti in range(ntypes):
        for tj in range(ntypes):
            net_idx = tj if type_one_side else (ti * ntypes + tj)
            fnet = filter_nets[net_idx]
            s_pad = -mean_blk[ti, tj, 0] / std_blk[ti, tj, 0]
            g_pad = _eval_mlp_tanh_torch(
                torch.tensor([[s_pad]], dtype=torch.float64), fnet
            )[0]
            pad_p = (g_pad * s_pad).detach()
            gr_base[ti] += (sel[tj] / float(n_sel)) * pad_p.numpy()

            def _pair_fn(
                r_1d: typing.Any,
                _ti: int = ti,
                _tj: int = tj,
                _pad: typing.Any = pad_p,
                _fnet: typing.Any = fnet,
            ) -> typing.Any:
                r_safe = torch.clamp(r_1d, min=1e-4)
                u = torch.clamp((r_safe - rcut_smth) / (rcut - rcut_smth), 0.0, 1.0)
                w = u * u * u * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0
                w = torch.where(r_1d < rcut, w, torch.zeros_like(w))
                s = w / r_safe
                s_norm = (s - mean_blk[_ti, _tj, 0]) / std_blk[_ti, _tj, 0]
                g_out = _eval_mlp_tanh_torch(s_norm.unsqueeze(-1), _fnet)
                delta_f0 = (g_out * s_norm.unsqueeze(-1) - _pad.unsqueeze(0)) / float(
                    n_sel
                )
                f1 = (
                    g_out
                    * (s / (r_safe * std_blk[_ti, _tj, 1])).unsqueeze(-1)
                    / float(n_sel)
                )
                return torch.cat([delta_f0, f1], dim=-1)

            pair_splines.append(
                _fit_hermite_spline_norm_torch(_pair_fn, r_stride, step=spline_step)
            )

    spline_packed = np.ascontiguousarray(np.concatenate(pair_splines, axis=0))
    return LoadedSeaModel(
        architecture="deepmd_se_e2_a",
        type_map=type_map,
        rcut=rcut,
        training_level="DeePMD SeA (se_e2_a)",
        spline_packed=spline_packed,
        gr_base=gr_base,
        fit_nets=tuple(fit_nets_list),
        bias_atom_e=bias_atom_e,
        out_bias=out_bias,
        out_std=out_std,
        m_channels=m_ch,
        axis_neuron=axis_neuron,
        spline_step=spline_step,
        r_stride=r_stride,
    )


def trace_sea_model(
    loaded: LoadedSeaModel,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a loaded DeePMD ``se_e2_a`` model through pure Array API into TensorIR."""
    ntypes = len(loaded.type_map)
    m_ch = loaded.m_channels
    m_lt = loaded.axis_neuron
    inv_step_exact = Fraction(1) / Fraction(str(loaded.spline_step))

    spline_packed_np = loaded.spline_packed.astype(edge_dtype)
    gr_base_np = loaded.gr_base.astype(edge_dtype)
    off_d_np = (
        np.arange(ntypes, dtype=np.float64) * (ntypes * loaded.r_stride)
    ).astype(edge_dtype)
    off_s_np = (np.arange(ntypes, dtype=np.float64) * loaded.r_stride).astype(
        edge_dtype
    )
    l_map_sea = np.array([0, 1, 1, 1], dtype=np.int64)

    def _sea_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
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
            (n_e, 2, m_ch),
        )
        rad4 = tr.take(rad, tr.asarray(l_map_sea, dtype="int64"), axis=1)
        ones_e = tr.reshape(tr.pow(r, 0), (n_e, 1))
        b4 = tr.concat([ones_e, g.edge_vec], axis=-1)
        msg = rad4 * tr.reshape(b4, (n_e, 4, 1))
        gr_t = tr.scatter_add(
            tr.zeros((n_a, 4, m_ch), dtype=edge_dtype), g.dst_idx, msg, axis=0
        )
        gr = tr.permute_dims(gr_t, (0, 2, 1))
        base_n = tr.take(tr.asarray(gr_base_np, dtype=edge_dtype), g.dst_type, axis=0)
        gr = gr + tr.concat(
            [
                tr.reshape(base_n, (n_a, m_ch, 1)),
                tr.zeros((n_a, m_ch, 3), dtype=edge_dtype),
            ],
            axis=2,
        )

        gr_lt = gr[:, :m_lt, :]
        desc = tr.reshape(
            tr.matmul(gr, tr.permute_dims(gr_lt, (0, 2, 1))), (n_a, m_ch * m_lt)
        )
        oh_n = tr.take(
            tr.asarray(np.eye(ntypes, dtype=edge_dtype), dtype=edge_dtype),
            g.dst_type,
            axis=0,
        )
        e_atom = None
        for ti in range(ntypes):
            h = desc
            layers = loaded.fit_nets[ti]
            for li, (w_np, b_np, idt_np) in enumerate(layers):
                z = tr.matmul(
                    h, tr.asarray(w_np.astype(edge_dtype), dtype=edge_dtype)
                ) + tr.asarray(b_np.astype(edge_dtype), dtype=edge_dtype)
                if li < len(layers) - 1:
                    z = tr.tanh(z)
                    z_s = (
                        z * tr.asarray(idt_np.astype(edge_dtype), dtype=edge_dtype)
                        if idt_np is not None
                        else z
                    )
                    in_dim, out_dim = int(w_np.shape[0]), int(w_np.shape[1])
                    if li > 0 and out_dim == in_dim:
                        h = h + z_s
                    elif li > 0 and out_dim == 2 * in_dim:
                        h = tr.concat([h, h], axis=-1) + z_s
                    else:
                        h = z_s
                else:
                    h = z
            e_ti = (tr.reshape(h, (n_a,)) + float(loaded.bias_atom_e[ti])) * float(
                loaded.out_std[ti]
            ) + float(loaded.out_bias[ti])
            term = e_ti * oh_n[:, ti]
            e_atom = term if e_atom is None else (e_atom + term)
        assert e_atom is not None
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        _sea_energy_fn,
        rcut=loaded.rcut,
        species=loaded.type_map,
        architecture=loaded.architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=False,
        training_level=loaded.training_level,
    )


def _load_and_trace_sea(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    spline_step: float = 0.01,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    loaded = load_sea_pth_model(source, spline_step=spline_step)
    if species is not None and tuple(species) != loaded.type_map:
        raise ValueError(
            f"se_e2_a frontend does not support species subsetting/reordering: "
            f"requested {tuple(species)!r}, checkpoint has {loaded.type_map!r}"
        )
    return trace_sea_model(
        loaded,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


register_mlip_frontend("sea", _load_and_trace_sea)
register_mlip_frontend("se_e2_a", _load_and_trace_sea)
