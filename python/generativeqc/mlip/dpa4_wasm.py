"""Compile DeePMD DPA4 (SeZM) and DPA4C checkpoints via Array API -> TensorIR -> WASM.

This module implements the offline model-compilation pipeline:
1. Deserialize a DeePMD ``DPA4`` (SeZM) or ``DPA4C`` checkpoint into pure
   Array-API ``deepmd.dpmodel``.
2. Trace the graph-native forward energy evaluation through GenerativeQC's
   :class:`~generativeqc.mlip.array_api_trace.ArrayApiTracer` (externalizing
   weights as static inputs rather than inlining them in IR).
3. Derive exact conservative analytic forces ``F = -dE/dR`` via TensorIR's
   reverse-mode AD (``transpose_program``) with zero hand-written gradients.
4. Plan and emit dynamic-extent C++17 + external ``weights.bin`` (FP32 or FP16
   on wire) + a compact model-agnostic C ABI molecular neighbor bridge, and
   optionally compile to WebAssembly (WASM32 SIMD + Eigen) with Emscripten.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import pickle
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc_compiler.array_api.array import SymbolicArray
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.webgpu_emit import pack_webgpu_dynamic_bundle

from .array_api_trace import (
    _TRACE_PATCH_LOCK,
    ArrayApiTracer,
    TracedMlipProgram,
    _DeferredIntGather,
    build_energy_and_forces_program,
    build_hvp_program,
)

# Periodic table symbols Z=1..118 matching standard IUPAC ordering.
_PERIODIC_SYMBOLS: tuple[str, ...] = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)

_DEFAULT_SCHEDULE = TensorSchedule(views=True, fuse=True, direct_gemm=True)


@dataclass(frozen=True)
class LoadedDpa4Model:
    """Deserialized pure Array-API DeePMD model with architecture metadata."""

    architecture: str  # "dpa4", "dpa4c", or "dpa3"
    dp_model: typing.Any
    type_map: tuple[str, ...]
    rcut: float
    charge_offset: int
    max_charge_bin: int
    max_spin_bin: int
    torch_oracle: typing.Any | None = None
    # DPA3 (se_repflow) fixed-capacity neighbor-list and frame-parameter metadata.
    e_sel: int = 0
    a_rcut: float = 0.0
    a_sel: int = 0
    numb_fparam: int = 0
    training_level: str = "wB97M-V/def2-TZVPD (OMol25-100M)"


@dataclass(frozen=True)
class Dpa4WasmArtifact:
    """Exported dynamic C++17 / WASM / WebGPU MLIP bundle on disk."""

    out_dir: Path
    manifest_path: Path
    cpp_path: Path
    wasm_path: Path | None
    js_glue_path: Path | None
    weight_shard_paths: tuple[Path, ...]
    manifest: dict[str, typing.Any]
    wasm_mt_path: Path | None = None
    js_mt_glue_path: Path | None = None
    webgpu_plan_path: Path | None = None
    webgpu_wgsl_path: Path | None = None
    hvp_cpp_path: Path | None = None
    hvp_wasm_path: Path | None = None
    hvp_js_glue_path: Path | None = None
    hvp_wasm_mt_path: Path | None = None
    hvp_js_mt_glue_path: Path | None = None
    hvp_webgpu_plan_path: Path | None = None
    hvp_webgpu_wgsl_path: Path | None = None


def load_dpa4_dpmodel(
    checkpoint_path: str | Path,
    *,
    keep_torch_oracle: bool = False,
    trust_checkpoint: bool = False,
) -> LoadedDpa4Model:
    """Load a DeePMD DPA4 (SeZM) or DPA4C ``.pt`` checkpoint into ``deepmd.dpmodel``.

    Parameters
    ----------
    checkpoint_path
        Path to a Hugging Face / DeePMD-kit ``.pt`` checkpoint file.
    keep_torch_oracle
        When True, retain the PyTorch model instance on ``torch_oracle`` for
        independent numerical parity verification.
    trust_checkpoint
        When False (default), deserialize via ``torch.load(..., weights_only=True)``
        to prevent arbitrary code execution from untrusted pickle streams.
        Set to True only for trusted legacy checkpoints that require
        unrestricted pickle deserialization; unrestricted loading is never
        invoked automatically as a fallback.
    """
    torch = importlib.import_module("torch")

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    try:
        ckpt = torch.load(
            str(path), map_location="cpu", weights_only=not trust_checkpoint
        )
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not trust_checkpoint:
            raise RuntimeError(
                f"restricted checkpoint loading (weights_only=True) failed for {path}; "
                "refusing automatic fallback to unrestricted pickle deserialization. "
                "If this legacy checkpoint is from a trusted source, re-run with "
                "trust_checkpoint=True (or --trust-checkpoint on the CLI)."
            ) from exc
        raise
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"unrecognized DeePMD checkpoint layout in {path}")
    state_dict = ckpt["model"]
    extra = state_dict.get("_extra_state", {})
    model_params = extra.get("model_params")
    if not isinstance(model_params, dict):
        raise TypeError(
            f"checkpoint {path} is missing dict model._extra_state.model_params"
        )

    desc_type = str(model_params.get("descriptor", {}).get("type", "")).lower()
    prefix = "model.Default."
    clean_sd = {
        k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)
    }

    if desc_type in ("dpa4", "sezm"):
        d4_emb = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.embedding")
        dm4 = importlib.import_module("deepmd.dpmodel.model.dpa4_model")
        pt_get_model = importlib.import_module("deepmd.pt.model.model").get_model

        m_pt = pt_get_model(model_params)
        missing, unexpected = m_pt.load_state_dict(clean_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"DPA4 state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        m_pt.eval()
        am = m_pt.serialize()["atomic_model"]
        vars_clean = {
            k: v
            for k, v in am.get("@variables", {}).items()
            if k in ("bias_atom_e", "out_bias", "out_std")
        }
        dp_model = dm4.DPA4EnergyModel.deserialize(
            {
                "@class": "Model",
                "type": "standard",
                "type_map": am["type_map"],
                "descriptor": am["descriptor"],
                "fitting": am["fitting"],
                "atom_exclude_types": am.get("atom_exclude_types", []),
                "pair_exclude_types": am.get("pair_exclude_types", []),
                "rcond": am.get("rcond", None),
                "preset_out_bias": am.get("preset_out_bias", None),
                "@variables": vars_clean,
                "@version": 2,
            }
        )
        cs_emb = getattr(
            dp_model.atomic_model.descriptor, "charge_spin_embedding", None
        )
        max_chg = (
            int(cs_emb.charge_embedding.adam_type_embedding.shape[0]) - 1
            if cs_emb is not None
            else 0
        )
        max_spin = (
            int(cs_emb.spin_embedding.adam_type_embedding.shape[0]) - 1
            if cs_emb is not None
            else 0
        )
        return LoadedDpa4Model(
            architecture="dpa4",
            dp_model=dp_model,
            type_map=tuple(dp_model.get_type_map()),
            rcut=float(dp_model.get_rcut()),
            charge_offset=int(d4_emb.CHARGE_OFFSET),
            max_charge_bin=max_chg,
            max_spin_bin=max_spin,
            torch_oracle=m_pt if keep_torch_oracle else None,
        )

    if desc_type == "dpa4c":
        importlib.import_module("deepmd.pt_expt")
        dp_base_model = importlib.import_module(
            "deepmd.dpmodel.model.base_model"
        ).BaseModel
        pt_expt_get_model = importlib.import_module("deepmd.pt_expt.model").get_model

        m_pt = pt_expt_get_model(model_params)
        missing, unexpected = m_pt.load_state_dict(clean_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"DPA4C state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        m_pt.eval()
        dp_model = dp_base_model.deserialize(m_pt.serialize())
        return LoadedDpa4Model(
            architecture="dpa4c",
            dp_model=dp_model,
            type_map=tuple(dp_model.get_type_map()),
            rcut=float(dp_model.get_rcut()),
            charge_offset=0,
            max_charge_bin=0,
            max_spin_bin=0,
            torch_oracle=m_pt if keep_torch_oracle else None,
        )

    raise ValueError(f"unsupported DeePMD descriptor type: {desc_type!r}")


def load_dpa3_dpmodel(
    checkpoint_path: str | Path,
    *,
    training_level: str = "wB97X/6-31G(d) (HORM Transition1x)",
) -> LoadedDpa4Model:
    """Load a DeePMD DPA3 (``se_repflow``) ``.dp`` file or ``.jax`` checkpoint into ``deepmd.dpmodel``.

    Parameters
    ----------
    checkpoint_path
        Path to a serialized ``.dp`` / ``.json`` model file or a JAX Orbax
        ``.jax`` checkpoint directory (such as HARP ``v1.0.0``).
    training_level
        Human-readable reference theory string written to ``manifest.json``.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"DPA3 checkpoint not found: {path}")

    dp_base_model = importlib.import_module("deepmd.dpmodel.model.base_model").BaseModel

    if path.is_dir() or path.suffix == ".jax":
        # Compatibility shim for Flax >=0.12 where nnx.Variable.set_value was
        # replaced by property assignment `.value = ...`.
        flax_nnx: typing.Any = importlib.import_module("flax.nnx")
        if not hasattr(flax_nnx.Variable, "set_value"):
            flax_nnx.Variable.set_value = lambda self, v: setattr(self, "value", v)
        jax_ser = importlib.import_module("deepmd.jax.utils.serialization")
        data = jax_ser.serialize_from_file(str(path))
    else:
        dp_ser = importlib.import_module("deepmd.dpmodel.utils.serialization")
        data = dp_ser.load_dp_model(str(path))

    model_dict = data["model"] if isinstance(data, dict) and "model" in data else data
    dp_model = dp_base_model.deserialize(model_dict)
    desc = dp_model.atomic_model.descriptor
    if not hasattr(desc, "repflows"):
        raise ValueError(
            f"expected a DPA3 descriptor with repflows, got {type(desc).__name__}"
        )
    repflows = desc.repflows
    if getattr(repflows, "use_dynamic_sel", False):
        raise NotImplementedError(
            "DPA3 dynamic_sel=True export is not yet supported; use fixed e_sel/a_sel models."
        )

    has_cs = bool(getattr(desc, "add_chg_spin_ebd", False))
    charge_offset = 0
    max_charge_bin = 0
    max_spin_bin = 0
    if has_cs:
        chg_state = importlib.import_module("deepmd.utils.charge_state")
        charge_offset = int(chg_state.CHARGE_OFFSET)
        max_charge_bin = int(chg_state.CHARGE_TABLE_ROWS) - 1
        max_spin_bin = int(chg_state.MULTIPLICITY_TABLE_ROWS) - 1

    fitting = dp_model.atomic_model.fitting_net
    numb_fparam = (
        int(fitting.get_dim_fparam()) if hasattr(fitting, "get_dim_fparam") else 0
    )

    return LoadedDpa4Model(
        architecture="dpa3",
        dp_model=dp_model,
        type_map=tuple(dp_model.get_type_map()),
        rcut=float(repflows.e_rcut),
        charge_offset=charge_offset,
        max_charge_bin=max_charge_bin,
        max_spin_bin=max_spin_bin,
        e_sel=int(repflows.e_sel),
        a_rcut=float(repflows.a_rcut),
        a_sel=int(repflows.a_sel),
        numb_fparam=numb_fparam,
        training_level=training_level,
    )


class _SymbolicEdgeIndex:
    """Array-API-compatible 2xE view wrapping separate ``src_idx`` and ``dst_idx`` inputs."""

    dtype = "int64"
    device = "cpu"

    def __init__(
        self,
        tracer: ArrayApiTracer,
        src_idx: SymbolicArray,
        dst_idx: SymbolicArray,
    ) -> None:
        self._tracer = tracer
        self._src = src_idx
        self._dst = dst_idx
        self.shape = (2, int(src_idx.shape[0]))

    def __array_namespace__(self, *, api_version: str | None = None) -> ArrayApiTracer:
        del api_version
        return self._tracer

    def __getitem__(self, key: object) -> SymbolicArray:
        row = key[0] if isinstance(key, tuple) else key
        if row == 0:
            return self._src
        if row == 1:
            return self._dst
        raise IndexError(f"invalid edge_index row selector: {key!r}")


@contextlib.contextmanager
def _patch_dpa4_helpers(
    tracer: ArrayApiTracer,
    charge_idx: SymbolicArray | None,
    spin_idx: SymbolicArray | None,
) -> typing.Iterator[None]:
    """Route deepmd's non-standard scatter/padding helpers into TensorIR during trace."""
    dp_aa = importlib.import_module("deepmd.dpmodel.array_api")
    d4_mod = importlib.import_module("deepmd.dpmodel.descriptor.dpa4")
    d4_att = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.attention")
    d4_blk = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.block")
    d4_ec = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.edge_cache")
    d4_emb = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.embedding")
    d4_so2 = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.so2")

    with _TRACE_PATCH_LOCK:
        saved: list[tuple[object, str, object]] = []
        orig_add_at = dp_aa.xp_add_at
        orig_max_at = getattr(d4_att, "xp_maximum_at", None)
        orig_sg = getattr(d4_att, "_stop_gradient", None)
        orig_remap = getattr(d4_emb, "remap_atype_to_padding", None)
        orig_cs_call = d4_emb.ChargeSpinEmbedding.call

        def _add_at(x: object, indices: object, values: object) -> object:
            if isinstance(x, SymbolicArray) or isinstance(values, SymbolicArray):
                return tracer.scatter_add(x, indices, values, axis=0)
            return orig_add_at(x, indices, values)

        def _max_at(x: object, indices: object, values: object) -> object:
            if isinstance(x, SymbolicArray) or isinstance(values, SymbolicArray):
                # DPA4 attention calls xp_maximum_at strictly as a gradient-invariant
                # softmax stabilization shift, so stop_gradient is exact here.
                return tracer.stop_gradient(
                    tracer.scatter_max(x, indices, values, axis=0)
                )
            if orig_max_at is None:
                raise RuntimeError("deepmd xp_maximum_at helper is unavailable")
            return orig_max_at(x, indices, values)

        def _stop_grad(x: object) -> object:
            if isinstance(x, SymbolicArray):
                return tracer.stop_gradient(x)
            if orig_sg is None:
                raise RuntimeError("deepmd _stop_gradient helper is unavailable")
            return orig_sg(x)

        def _remap(atype: object, ntypes_plus_1: int) -> object:
            if isinstance(atype, (SymbolicArray, _DeferredIntGather)):
                return atype
            if orig_remap is None:
                raise RuntimeError(
                    "deepmd remap_atype_to_padding helper is unavailable"
                )
            return orig_remap(atype, ntypes_plus_1)

        def _cs_call(self: typing.Any, charge_spin: object) -> object:
            if isinstance(charge_spin, SymbolicArray):
                assert charge_idx is not None and spin_idx is not None
                ce = self.charge_embedding(charge_idx)
                se = self.spin_embedding(spin_idx)
                return self.mix_layer(tracer.concat((ce, se), axis=-1))
            return orig_cs_call(self, charge_spin)

        saved.append((d4_emb.ChargeSpinEmbedding, "call", orig_cs_call))
        d4_emb.ChargeSpinEmbedding.call = _cs_call

        for mod in (dp_aa, d4_mod, d4_ec, d4_emb, d4_blk, d4_att, d4_so2):
            for attr, fn in (
                ("xp_add_at", _add_at),
                ("xp_maximum_at", _max_at),
                ("_stop_gradient", _stop_grad),
                ("remap_atype_to_padding", _remap),
            ):
                if hasattr(mod, attr):
                    saved.append((mod, attr, getattr(mod, attr)))
                    setattr(mod, attr, fn)

        try:
            yield
        finally:
            for mod, attr, val in reversed(saved):
                setattr(mod, attr, val)


def trace_dpa4_model(
    loaded: LoadedDpa4Model,
    *,
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> TracedMlipProgram:
    """Trace a loaded DPA4 (SeZM) model through Array API + TensorIR reverse-mode AD."""
    neighbor_graph_cls = importlib.import_module(
        "deepmd.dpmodel.utils.neighbor_graph"
    ).NeighborGraph

    if loaded.architecture != "dpa4":
        raise NotImplementedError(
            f"trace_dpa4_model currently targets DPA4 (SeZM), got {loaded.architecture!r}"
        )

    tracer = ArrayApiTracer(weight_min_elements=1)
    n_tr = int(trace_n_atoms)
    e_tr = int(trace_n_edges)

    coords = tracer.register_input(
        "coords", (n_tr, 3), dtype="float32", differentiable=True
    )
    atype = tracer.register_input("atype", (n_tr,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    edge_mask = tracer.register_input("edge_mask", (e_tr,), dtype="bool")

    has_cs = (
        getattr(loaded.dp_model.atomic_model.descriptor, "charge_spin_embedding", None)
        is not None
    )
    charge_idx = (
        tracer.register_input("charge_idx", (1,), dtype="int64") if has_cs else None
    )
    spin_idx = (
        tracer.register_input("spin_idx", (1,), dtype="int64") if has_cs else None
    )
    dummy_cs = (
        tracer.register_input("charge_spin_unused", (1, 2), dtype="float32")
        if has_cs
        else None
    )

    with tracer.activate(), _patch_dpa4_helpers(tracer, charge_idx, spin_idx):
        edge_vec = tracer.subtract(
            tracer.take(coords, src_idx, axis=0),
            tracer.take(coords, dst_idx, axis=0),
        )
        graph = neighbor_graph_cls(
            edge_index=_SymbolicEdgeIndex(tracer, src_idx, dst_idx),
            edge_vec=edge_vec,
            edge_mask=edge_mask,
            n_node=np.array([n_tr], dtype=np.int64),
        )
        desc, _ = loaded.dp_model.atomic_model.descriptor.call_graph(
            graph, atype, charge_spin=dummy_cs
        )
        fit = loaded.dp_model.atomic_model.fitting_net.call(
            tracer.reshape(desc, (1, n_tr, -1)),
            tracer.reshape(atype, (1, n_tr)),
        )
        ener_atom = tracer.reshape(fit["energy"], (n_tr,))
        out_bias_np = np.asarray(
            loaded.dp_model.atomic_model.out_bias[0, :, 0], dtype=np.float64
        )
        out_bias = tracer.asarray(out_bias_np, dtype="float64")
        atom_bias = tracer.take(out_bias, atype, axis=0)
        total_energy = tracer.sum(
            tracer.add(tracer.astype(ener_atom, "float64"), atom_bias), axis=0
        )

    return build_energy_and_forces_program(
        total_energy,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_mask": {0: "E"},
        },
        symbol_order=("N", "E"),
    )


def _stable_tracer_sigmoid(tracer: ArrayApiTracer, x: SymbolicArray) -> SymbolicArray:
    """Overflow-free FP32 sigmoid via compact [-80, 80] clamp so AD stays NaN-free and minimal."""
    # exp(80) = 5.54e34 < FLT_MAX (3.4e38) and sigmoid(-80) = 1.8e-35, keeping
    # both forward and reverse-mode AD finite with only 1 intermediate tensor.
    x_safe = tracer.clip(x, -80.0, 80.0)
    return tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.negative(x_safe))))


def _make_stable_silut(
    tracer: ArrayApiTracer, activation_function: str
) -> typing.Callable[[object], object]:
    """Build a numerically stable ``silut:<threshold>`` activation matching DeePMD-kit."""
    threshold = (
        float(activation_function.split(":")[-1]) if ":" in activation_function else 3.0
    )
    sig_t = float(1.0 / (1.0 + np.exp(-threshold)))
    slope = float(sig_t + threshold * sig_t * (1.0 - sig_t))
    const = float(threshold * sig_t)

    def _fn(x: object) -> object:
        v = tracer._as_vibe(x)
        return tracer.where(
            v < threshold,
            tracer.multiply(v, _stable_tracer_sigmoid(tracer, v)),
            tracer.add(
                tracer.tanh(tracer.multiply(slope, tracer.subtract(v, threshold))),
                const,
            ),
        )

    return _fn


def trace_dpa3_model(
    loaded: LoadedDpa4Model,
    *,
    trace_n_atoms: int = 7,
) -> TracedMlipProgram:
    """Trace a loaded DPA3 (``se_repflow``) model through Array API + TensorIR reverse-mode AD.

    Uses a single dynamic symbol ``N`` (atom count) with fixed neighbor capacities
    ``e_sel`` and ``a_sel`` matching ``DescrptBlockRepflows(use_dynamic_sel=False)``.
    The flattened 1D ``int64`` neighbor list ``nlist`` has symbolic extent ``e_sel * N``,
    allowing all coordinate and node-feature gathers to lower directly to TensorIR's
    1D ``runtime_indexed_select`` and exact reverse-mode ``runtime_indexed_scatter_add``.
    """
    if loaded.architecture != "dpa3":
        raise NotImplementedError(
            f"trace_dpa3_model requires architecture='dpa3', got {loaded.architecture!r}"
        )

    desc = loaded.dp_model.atomic_model.descriptor
    repflows = desc.repflows
    fitting = loaded.dp_model.atomic_model.fitting_net
    n_tr = int(trace_n_atoms)
    e_sel = int(repflows.e_sel)
    a_sel = int(repflows.a_sel)

    dp_aa: typing.Any = importlib.import_module("deepmd.dpmodel.array_api")
    env_mod: typing.Any = importlib.import_module("deepmd.dpmodel.utils.env_mat")
    rf_mod: typing.Any = importlib.import_module("deepmd.dpmodel.descriptor.repflows")
    rp_mod: typing.Any = importlib.import_module("deepmd.dpmodel.descriptor.repformers")
    sg_mod: typing.Any = importlib.import_module("deepmd.dpmodel.utils.safe_gradient")
    net_mod: typing.Any = importlib.import_module("deepmd.dpmodel.utils.network")

    tracer = ArrayApiTracer(weight_min_elements=1)
    coords = tracer.register_input(
        "coords", (n_tr, 3), dtype="float32", differentiable=True
    )
    atype = tracer.register_input("atype", (n_tr,), dtype="int64")
    # Flattened (N * e_sel,) int64 neighbor indices (0 in padded slots, guarded by nlist_mask).
    nlist_flat = tracer.register_input("nlist", (n_tr * e_sel,), dtype="int64")
    nlist_mask_2d = tracer.register_input("nlist_mask", (n_tr, e_sel), dtype="bool")

    has_cs = bool(getattr(desc, "add_chg_spin_ebd", False))
    charge_idx = (
        tracer.register_input("charge_idx", (1,), dtype="int64") if has_cs else None
    )
    spin_idx = (
        tracer.register_input("spin_idx", (1,), dtype="int64") if has_cs else None
    )
    numb_fparam = int(loaded.numb_fparam)
    fparam = (
        tracer.register_input("fparam", (1, numb_fparam), dtype="float32")
        if numb_fparam > 0
        else None
    )

    with _TRACE_PATCH_LOCK, tracer.activate():
        saved: list[tuple[object, str, object]] = []

        # 1. Replace _make_nei_g1 with a direct 1D take over nlist_flat (nf=1).
        def _make_nei_g1_traced(g1_ext: object, _nlist: object) -> object:
            if isinstance(g1_ext, SymbolicArray):
                ng1 = int(g1_ext.shape[-1])
                g1_2d = tracer.reshape(g1_ext, (n_tr, ng1))
                gathered = tracer.take(g1_2d, nlist_flat, axis=0)
                return tracer.reshape(gathered, (1, n_tr, e_sel, ng1))
            return orig_make_nei_g1(g1_ext, _nlist)

        orig_make_nei_g1 = rp_mod._make_nei_g1
        for mod in (rp_mod, rf_mod):
            if hasattr(mod, "_make_nei_g1"):
                saved.append((mod, "_make_nei_g1", mod._make_nei_g1))
                mod._make_nei_g1 = _make_nei_g1_traced

        # 2. Replace deepmd's sigmoid_t (xp_sig) with overflow-free sigmoid
        #    so silut:10.0 / silu never produces exp(large) -> NaN during reverse AD.
        orig_xp_sig = getattr(dp_aa, "xp_sig", None)
        if orig_xp_sig is not None:

            def _xp_sig_traced(x: object) -> object:
                if isinstance(x, SymbolicArray):
                    return _stable_tracer_sigmoid(tracer, x)
                return orig_xp_sig(x)

            for mod in (dp_aa, net_mod):
                if hasattr(mod, "xp_sig"):
                    saved.append((mod, "xp_sig", mod.xp_sig))
                    mod.xp_sig = _xp_sig_traced

        # Also patch any already-bound silut closures on descriptor/repflow/fitting layers.
        silut_cache: dict[str, typing.Callable[[object], object]] = {}

        def _patch_act_attr(obj: object, attr: str, act_name: str | None) -> None:
            if not act_name:
                return
            low = act_name.lower()
            if low.startswith(("silut", "custom_silu")):
                if low not in silut_cache:
                    silut_cache[low] = _make_stable_silut(tracer, low)
                if hasattr(obj, attr):
                    saved.append((obj, attr, getattr(obj, attr)))
                    setattr(obj, attr, silut_cache[low])

        _patch_act_attr(
            desc, "cs_activation_fn", getattr(desc, "activation_function", None)
        )
        _patch_act_attr(repflows, "act", getattr(repflows, "activation_function", None))
        for layer in repflows.layers:
            _patch_act_attr(layer, "act", getattr(layer, "activation_function", None))
        nets_seq = getattr(fitting.nets, "_networks", None)
        if nets_seq is None:
            nets_seq = [fitting.nets[()]]
        for net in nets_seq:
            if net is None:
                continue
            for layer in getattr(net, "layers", ()):
                _patch_act_attr(
                    layer,
                    "activation_function_fn",
                    getattr(layer, "activation_function", None),
                )

        # Patch NativeLayer.call activation lookup if it calls get_activation_fn dynamically.
        orig_get_act = net_mod.get_activation_fn

        def _get_act_traced(name: str) -> typing.Callable[[object], object]:
            low = name.lower()
            if low.startswith(("silut", "custom_silu")):
                if low not in silut_cache:
                    silut_cache[low] = _make_stable_silut(tracer, low)
                return silut_cache[low]
            return orig_get_act(name)

        saved.append((net_mod, "get_activation_fn", orig_get_act))
        net_mod.get_activation_fn = _get_act_traced

        try:
            # --- Step A: Type & charge/spin node embedding ---
            type_embedding = desc.type_embedding.call()
            node_ebd_ext = tracer.reshape(
                tracer.take(type_embedding, atype, axis=0),
                (1, n_tr, int(desc.tebd_dim)),
            )
            if has_cs:
                assert charge_idx is not None and spin_idx is not None
                chg_tebd = desc.chg_embedding.call()
                spin_tebd = desc.spin_embedding.call()
                chg_ebd = tracer.take(chg_tebd, charge_idx, axis=0)  # (1, D)
                spin_ebd = tracer.take(spin_tebd, spin_idx, axis=0)  # (1, D)
                cs_cat = tracer.concat((chg_ebd, spin_ebd), axis=-1)
                sys_cs_embd = desc.cs_activation_fn(desc.mix_cs_mlp.call(cs_cat))
                node_ebd_ext = tracer.add(
                    node_ebd_ext, tracer.expand_dims(sys_cs_embd, axis=1)
                )

            # --- Step B: Edge & angle environment matrices (nf=1, nall=nloc=N) ---
            mask3 = tracer.reshape(nlist_mask_2d, (1, n_tr, e_sel))
            assert isinstance(mask3, SymbolicArray)
            mask4 = tracer.expand_dims(mask3, axis=-1)
            mask4_f = tracer.astype(mask4, "float32")
            inv_mask4_f = tracer.astype(tracer.logical_not(mask4), "float32")

            coord_r = tracer.reshape(
                tracer.take(coords, nlist_flat, axis=0), (1, n_tr, e_sel, 3)
            )
            coord_l = tracer.reshape(coords, (1, n_tr, 1, 3))
            diff_raw = tracer.subtract(coord_r, coord_l)
            diff = tracer.multiply(diff_raw, mask4_f)
            length = tracer.add(
                sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True),
                inv_mask4_f,
            )
            prot = float(repflows.env_protection)
            denom = tracer.add(length, prot) if prot != 0.0 else length
            t0 = tracer.divide(1.0, denom)
            t1 = tracer.divide(diff, tracer.multiply(denom, denom))
            sw_fn = (
                env_mod.compute_exp_sw
                if repflows.use_exp_switch
                else env_mod.compute_smooth_weight
            )
            sw_raw = sw_fn(length, float(repflows.e_rcut_smth), float(repflows.e_rcut))
            sw4 = tracer.multiply(sw_raw, mask4_f)
            dmatrix = tracer.multiply(tracer.concat((t0, t1), axis=-1), sw4)

            # Apply davg / dstd normalization (fast scalar path when uniform, e.g. HARP).
            davg_np = np.asarray(repflows["davg"], dtype=np.float32)
            dstd_np = np.asarray(repflows["dstd"], dtype=np.float32)
            if np.any(davg_np != 0.0):
                if float(np.min(davg_np)) == float(np.max(davg_np)):
                    dmatrix = tracer.subtract(dmatrix, float(davg_np.flat[0]))
                else:
                    davg_sym = tracer.asarray(davg_np, dtype="float32")
                    davg_atom = tracer.reshape(
                        tracer.take(davg_sym, atype, axis=0), (1, n_tr, e_sel, 4)
                    )
                    dmatrix = tracer.subtract(dmatrix, davg_atom)
            if float(np.min(dstd_np)) == float(np.max(dstd_np)):
                inv_std = float(1.0 / float(dstd_np.flat[0]))
                if inv_std != 1.0:
                    dmatrix = tracer.multiply(dmatrix, inv_std)
            else:
                dstd_sym = tracer.asarray(dstd_np, dtype="float32")
                dstd_atom = tracer.reshape(
                    tracer.take(dstd_sym, atype, axis=0), (1, n_tr, e_sel, 4)
                )
                dmatrix = tracer.divide(dmatrix, dstd_atom)

            sw = tracer.reshape(sw4, (1, n_tr, e_sel))

            # Angle environment (first a_sel slots masked by distance < a_rcut).
            diff_a_raw = diff[:, :, :a_sel, :]
            a_dist_mask = sg_mod.safe_for_vector_norm(diff_a_raw, axis=-1) < float(
                repflows.a_rcut
            )
            a_nlist_mask = tracer.logical_and(mask3[:, :, :a_sel], a_dist_mask)
            a_mask4 = tracer.expand_dims(a_nlist_mask, axis=-1)
            a_mask4_f = tracer.astype(a_mask4, "float32")
            a_inv_mask4_f = tracer.astype(tracer.logical_not(a_mask4), "float32")
            a_diff = tracer.multiply(diff_a_raw, a_mask4_f)
            a_length = tracer.add(
                sg_mod.safe_for_vector_norm(a_diff, axis=-1, keepdims=True),
                a_inv_mask4_f,
            )
            a_sw_raw = sw_fn(
                a_length, float(repflows.a_rcut_smth), float(repflows.a_rcut)
            )
            a_sw = tracer.reshape(
                tracer.multiply(a_sw_raw, a_mask4_f), (1, n_tr, a_sel)
            )

            # --- Step C: Edge, angle, and node embeddings + 12 RepFlow layers ---
            node_ebd = repflows.act(node_ebd_ext)
            if repflows.edge_init_use_dist:
                edge_input = sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True)
            else:
                edge_input = dmatrix[:, :, :, :1]
            h2 = dmatrix[:, :, :, 1:]

            norm_a = tracer.divide(
                a_diff,
                tracer.add(
                    sg_mod.safe_for_vector_norm(a_diff, axis=-1, keepdims=True), 1e-6
                ),
            )
            cosine_ij = tracer.multiply(
                tracer.matmul(norm_a, tracer.matrix_transpose(norm_a)),
                1.0 - 1e-6,
            )
            angle_input = tracer.divide(
                tracer.reshape(cosine_ij, (1, n_tr, a_sel, a_sel, 1)),
                float(math.sqrt(math.pi)),
            )

            if not repflows.edge_init_use_dist:
                edge_ebd = repflows.act(repflows.edge_embd(edge_input))
            else:
                edge_ebd = repflows.edge_embd(edge_input)
            angle_ebd = repflows.angle_embd(angle_input)

            # Dummy placeholders unused when use_dynamic_sel=False (must share tracer namespace).
            dummy_idx = tracer.zeros((2, 1), dtype="int64")
            dummy_aidx = tracer.zeros((3, 1), dtype="int64")
            nlist_3d_view = tracer.reshape(nlist_flat, (1, n_tr, e_sel))
            for layer in repflows.layers:
                node_ebd, edge_ebd, angle_ebd = layer.call(
                    node_ebd,
                    edge_ebd,
                    h2,
                    angle_ebd,
                    nlist_3d_view,
                    mask3,
                    sw,
                    nlist_3d_view,
                    a_nlist_mask,
                    a_sw,
                    edge_index=dummy_idx,
                    angle_index=dummy_aidx,
                )

            if desc.concat_output_tebd:
                node_ebd = tracer.concat((node_ebd, node_ebd_ext), axis=-1)

            # --- Step D: Fitting network + atomic energy bias/std in FP64 ---
            fit = fitting.call(
                node_ebd,
                tracer.reshape(atype, (1, n_tr)),
                fparam=fparam,
            )
            ener_atom = tracer.astype(tracer.reshape(fit["energy"], (n_tr,)), "float64")

            # BaseAtomicModel.apply_out_stat adds out_bias only (out_std is
            # bookkeeping metadata from compute_output_stats and is never
            # multiplied into predicted atomic energies).
            out_bias_np = np.asarray(
                loaded.dp_model.atomic_model.out_bias[0, :, 0], dtype=np.float64
            )
            out_bias = tracer.asarray(out_bias_np, dtype="float64")
            atom_bias = tracer.take(out_bias, atype, axis=0)
            total_energy = tracer.sum(tracer.add(ener_atom, atom_bias), axis=0)
        finally:
            for obj, attr, val in reversed(saved):
                setattr(obj, attr, val)

    return build_energy_and_forces_program(
        total_energy,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "nlist": {0: ("N", e_sel)},
            "nlist_mask": {0: "N"},
        },
        symbol_order=("N",),
    )


def _build_molecular_bridge_cpp(
    loaded: LoadedDpa4Model,
    manifest: typing.Mapping[str, typing.Any],
    *,
    prefix: str = "gqc_",
) -> str:
    """Emit model-agnostic C ABI wrapper ``mlip_*`` around the generated dynamic plan."""
    z_to_type = [-1] * len(_PERIODIC_SYMBOLS)
    sym_to_z = {sym: z for z, sym in enumerate(_PERIODIC_SYMBOLS) if sym}
    for t_idx, sym in enumerate(loaded.type_map):
        z = sym_to_z.get(sym)
        if z is not None:
            z_to_type[z] = t_idx

    dyn_in = manifest["dynamic_inputs"]
    out_meta = manifest["outputs"]
    slot_coords = int(dyn_in["coords"]["slot"])
    slot_atype = int(dyn_in["atype"]["slot"])
    slot_charge = int(dyn_in["charge_idx"]["slot"]) if "charge_idx" in dyn_in else -1
    slot_spin = int(dyn_in["spin_idx"]["slot"]) if "spin_idx" in dyn_in else -1
    slot_energy = int(out_meta["energy"]["slot"])
    slot_forces = int(out_meta["forces"]["slot"])

    z_table_str = ", ".join(str(v) for v in z_to_type)

    if loaded.architecture == "dpa3":
        slot_nlist = int(dyn_in["nlist"]["slot"])
        slot_nlist_mask = int(dyn_in["nlist_mask"]["slot"])
        slot_fparam = int(dyn_in["fparam"]["slot"]) if "fparam" in dyn_in else -1
        e_sel = int(loaded.e_sel)
        return f"""
// Model-agnostic molecular evaluation C ABI (DPA3 sorted padded nlist + element map + (charge, spin))
#include <algorithm>
#include <utility>

namespace gqc_mlip_bridge {{

static constexpr double kRcutAngstrom = {loaded.rcut:.17g};
static constexpr double kRcut2 = kRcutAngstrom * kRcutAngstrom;
static constexpr int kESel = {e_sel};
static constexpr int kChargeOffset = {loaded.charge_offset};
static constexpr int kMaxChargeBin = {loaded.max_charge_bin};
static constexpr int kMaxSpinBin = {loaded.max_spin_bin};
static constexpr int kZToType[{len(z_to_type)}] = {{ {z_table_str} }};

static inline int clamp_int(int v, int lo, int hi) noexcept {{
    return v < lo ? lo : (v > hi ? hi : v);
}}

}}  // namespace gqc_mlip_bridge

extern "C" {{

void* mlip_create() {{
    return {prefix}model_create();
}}

void mlip_destroy(void* ctx) {{
    {prefix}model_destroy(ctx);
}}

std::size_t mlip_weights_bytes() {{
    return {prefix}model_weights_bytes();
}}

int mlip_load_weights(void* ctx, const unsigned char* blob, std::size_t nbytes) {{
    return {prefix}model_load_weights(ctx, blob, nbytes);
}}

double mlip_rcut_angstrom() {{
    return gqc_mlip_bridge::kRcutAngstrom;
}}

int mlip_supports_atomic_number(int atomic_number) {{
    if (atomic_number <= 0 || atomic_number >= {len(z_to_type)}) return 0;
    return gqc_mlip_bridge::kZToType[atomic_number] >= 0 ? 1 : 0;
}}

int mlip_thread_count() {{
    return static_cast<int>(generativeqc_tensor_cpu_resident::resident_thread_count());
}}

int mlip_eval(void* ctx, int n_atoms, const double* coords_ang,
              const int* atomic_numbers, double charge, double multiplicity,
              double* out_energy_ev, double* out_forces_ev_per_ang) {{
    if (!ctx || n_atoms <= 0 || !coords_ang || !atomic_numbers || !out_energy_ev) {{
        return -1;
    }}
    std::vector<std::int64_t> atype(static_cast<std::size_t>(n_atoms));
    std::vector<float> coords_f32(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_f32[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<float>(coords_ang[i * 3 + 0]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<float>(coords_ang[i * 3 + 1]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<float>(coords_ang[i * 3 + 2]);
    }}

    // Build distance-sorted padded neighbor list (N x kESel), matching deepmd build_neighbor_list.
    const std::size_t total_slots = static_cast<std::size_t>(n_atoms) * static_cast<std::size_t>(gqc_mlip_bridge::kESel);
    std::vector<std::int64_t> nlist(total_slots, 0);
    std::vector<std::uint8_t> nlist_mask(total_slots, 0u);
    std::vector<std::pair<double, int>> row_nbors;
    row_nbors.reserve(static_cast<std::size_t>(n_atoms));
    for (int i = 0; i < n_atoms; ++i) {{
        row_nbors.clear();
        const double xi = coords_ang[i * 3 + 0];
        const double yi = coords_ang[i * 3 + 1];
        const double zi = coords_ang[i * 3 + 2];
        for (int j = 0; j < n_atoms; ++j) {{
            if (i == j) continue;
            const double dx = coords_ang[j * 3 + 0] - xi;
            const double dy = coords_ang[j * 3 + 1] - yi;
            const double dz = coords_ang[j * 3 + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < gqc_mlip_bridge::kRcut2) {{
                row_nbors.emplace_back(r2, j);
            }}
        }}
        std::sort(row_nbors.begin(), row_nbors.end());
        const int keep = std::min<int>(static_cast<int>(row_nbors.size()), gqc_mlip_bridge::kESel);
        const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(gqc_mlip_bridge::kESel);
        for (int k = 0; k < keep; ++k) {{
            nlist[base + static_cast<std::size_t>(k)] = static_cast<std::int64_t>(row_nbors[static_cast<std::size_t>(k)].second);
            nlist_mask[base + static_cast<std::size_t>(k)] = 1u;
        }}
    }}

    const std::int32_t syms[1] = {{ static_cast<std::int32_t>(n_atoms) }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 1u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_f32.data(), coords_f32.size() * sizeof(float));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist}u), nlist.data(), nlist.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist_mask}u), nlist_mask.data(), nlist_mask.size() * sizeof(std::uint8_t));

    if ({slot_charge} >= 0) {{
        const std::int64_t cbin = static_cast<std::int64_t>(
            gqc_mlip_bridge::clamp_int(
                static_cast<int>(std::llround(charge)) + gqc_mlip_bridge::kChargeOffset,
                0, gqc_mlip_bridge::kMaxChargeBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_charge})), &cbin, sizeof(cbin));
    }}
    if ({slot_spin} >= 0) {{
        const std::int64_t sbin = static_cast<std::int64_t>(
            gqc_mlip_bridge::clamp_int(
                static_cast<int>(std::llround(multiplicity)),
                0, gqc_mlip_bridge::kMaxSpinBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_spin})), &sbin, sizeof(sbin));
    }}
    if ({slot_fparam} >= 0) {{
        const float fp[2] = {{ static_cast<float>(charge), static_cast<float>(multiplicity) }};
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_fparam})), fp, sizeof(fp));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;

    double energy_ev = 0.0;
    std::memcpy(&energy_ev, {prefix}model_slot_ptr(ctx, {slot_energy}u), sizeof(double));
    *out_energy_ev = energy_ev;

    if (out_forces_ev_per_ang) {{
        const unsigned char* p_f = {prefix}model_slot_ptr(ctx, {slot_forces}u);
        for (int i = 0; i < n_atoms * 3; ++i) {{
            float fv = 0.0f;
            std::memcpy(&fv, p_f + static_cast<std::size_t>(i) * sizeof(float), sizeof(float));
            out_forces_ev_per_ang[i] = static_cast<double>(fv);
        }}
    }}
    return 0;
}}

}}  // extern "C"
"""

    slot_src = int(dyn_in["src_idx"]["slot"])
    slot_dst = int(dyn_in["dst_idx"]["slot"])
    slot_mask = int(dyn_in["edge_mask"]["slot"]) if "edge_mask" in dyn_in else -1
    return f"""
// Model-agnostic molecular evaluation C ABI (neighbor list + element map + (charge, spin))
namespace gqc_mlip_bridge {{

static constexpr double kRcutAngstrom = {loaded.rcut:.17g};
static constexpr double kRcut2 = kRcutAngstrom * kRcutAngstrom;
static constexpr int kChargeOffset = {loaded.charge_offset};
static constexpr int kMaxChargeBin = {loaded.max_charge_bin};
static constexpr int kMaxSpinBin = {loaded.max_spin_bin};
static constexpr int kZToType[{len(z_to_type)}] = {{ {z_table_str} }};

static inline int clamp_int(int v, int lo, int hi) noexcept {{
    return v < lo ? lo : (v > hi ? hi : v);
}}

}}  // namespace gqc_mlip_bridge

extern "C" {{

void* mlip_create() {{
    return {prefix}model_create();
}}

void mlip_destroy(void* ctx) {{
    {prefix}model_destroy(ctx);
}}

std::size_t mlip_weights_bytes() {{
    return {prefix}model_weights_bytes();
}}

int mlip_load_weights(void* ctx, const unsigned char* blob, std::size_t nbytes) {{
    return {prefix}model_load_weights(ctx, blob, nbytes);
}}

double mlip_rcut_angstrom() {{
    return gqc_mlip_bridge::kRcutAngstrom;
}}

int mlip_supports_atomic_number(int atomic_number) {{
    if (atomic_number <= 0 || atomic_number >= {len(z_to_type)}) return 0;
    return gqc_mlip_bridge::kZToType[atomic_number] >= 0 ? 1 : 0;
}}

int mlip_thread_count() {{
    return static_cast<int>(generativeqc_tensor_cpu_resident::resident_thread_count());
}}

int mlip_eval(void* ctx, int n_atoms, const double* coords_ang,
              const int* atomic_numbers, double charge, double multiplicity,
              double* out_energy_ev, double* out_forces_ev_per_ang) {{
    if (!ctx || n_atoms <= 0 || !coords_ang || !atomic_numbers || !out_energy_ev) {{
        return -1;
    }}
    std::vector<std::int64_t> atype(static_cast<std::size_t>(n_atoms));
    std::vector<float> coords_f32(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_f32[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<float>(coords_ang[i * 3 + 0]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<float>(coords_ang[i * 3 + 1]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<float>(coords_ang[i * 3 + 2]);
    }}

    // Build directed molecular neighbor graph (all pairs i != j with r_ij < rcut).
    std::vector<std::int64_t> src_idx;
    std::vector<std::int64_t> dst_idx;
    src_idx.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    dst_idx.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    for (int i = 0; i < n_atoms; ++i) {{
        const double xi = coords_ang[i * 3 + 0];
        const double yi = coords_ang[i * 3 + 1];
        const double zi = coords_ang[i * 3 + 2];
        for (int j = 0; j < n_atoms; ++j) {{
            if (i == j) continue;
            const double dx = coords_ang[j * 3 + 0] - xi;
            const double dy = coords_ang[j * 3 + 1] - yi;
            const double dz = coords_ang[j * 3 + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < gqc_mlip_bridge::kRcut2) {{
                src_idx.push_back(static_cast<std::int64_t>(j));
                dst_idx.push_back(static_cast<std::int64_t>(i));
            }}
        }}
    }}

    const std::int32_t syms[2] = {{
        static_cast<std::int32_t>(n_atoms),
        static_cast<std::int32_t>(src_idx.size())
    }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 2u);
    if (prep_rc != 0) return prep_rc;

    unsigned char* p_coords = {prefix}model_slot_ptr(ctx, {slot_coords}u);
    unsigned char* p_atype = {prefix}model_slot_ptr(ctx, {slot_atype}u);
    std::memcpy(p_coords, coords_f32.data(), coords_f32.size() * sizeof(float));
    std::memcpy(p_atype, atype.data(), atype.size() * sizeof(std::int64_t));

    if (!src_idx.empty()) {{
        unsigned char* p_src = {prefix}model_slot_ptr(ctx, {slot_src}u);
        unsigned char* p_dst = {prefix}model_slot_ptr(ctx, {slot_dst}u);
        std::memcpy(p_src, src_idx.data(), src_idx.size() * sizeof(std::int64_t));
        std::memcpy(p_dst, dst_idx.data(), dst_idx.size() * sizeof(std::int64_t));
        if ({slot_mask} >= 0) {{
            unsigned char* p_mask = {prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_mask}));
            std::memset(p_mask, 1, src_idx.size());
        }}
    }}
    if ({slot_charge} >= 0) {{
        const std::int64_t cbin = static_cast<std::int64_t>(
            gqc_mlip_bridge::clamp_int(
                static_cast<int>(std::llround(charge)) + gqc_mlip_bridge::kChargeOffset,
                0, gqc_mlip_bridge::kMaxChargeBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_charge})), &cbin, sizeof(cbin));
    }}
    if ({slot_spin} >= 0) {{
        const std::int64_t sbin = static_cast<std::int64_t>(
            gqc_mlip_bridge::clamp_int(
                static_cast<int>(std::llround(multiplicity)),
                0, gqc_mlip_bridge::kMaxSpinBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_spin})), &sbin, sizeof(sbin));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;

    double energy_ev = 0.0;
    std::memcpy(&energy_ev, {prefix}model_slot_ptr(ctx, {slot_energy}u), sizeof(double));
    *out_energy_ev = energy_ev;

    if (out_forces_ev_per_ang) {{
        const unsigned char* p_f = {prefix}model_slot_ptr(ctx, {slot_forces}u);
        for (int i = 0; i < n_atoms * 3; ++i) {{
            float fv = 0.0f;
            std::memcpy(&fv, p_f + static_cast<std::size_t>(i) * sizeof(float), sizeof(float));
            out_forces_ev_per_ang[i] = static_cast<double>(fv);
        }}
    }}
    return 0;
}}

}}  // extern "C"
"""


def _build_molecular_hvp_bridge_cpp(
    loaded: LoadedDpa4Model,
    manifest: typing.Mapping[str, typing.Any],
    *,
    prefix: str = "gqc_hvp_",
) -> str:
    """Emit model-agnostic analytic HVP C ABI wrapper ``mlip_hvp_*`` around a dynamic HVP plan.

    Evaluates ``H · v = -dF/dR · v`` (eV / Angstrom^2 for unit basis vectors ``v``)
    reusing the exact same external ``weights.bin`` blob as the primary E/F module.
    """
    z_to_type = [-1] * len(_PERIODIC_SYMBOLS)
    sym_to_z = {sym: z for z, sym in enumerate(_PERIODIC_SYMBOLS) if sym}
    for t_idx, sym in enumerate(loaded.type_map):
        z = sym_to_z.get(sym)
        if z is not None:
            z_to_type[z] = t_idx

    dyn_in = manifest["dynamic_inputs"]
    out_meta = manifest["outputs"]
    slot_coords = int(dyn_in["coords"]["slot"])
    slot_d_coords = int(dyn_in["d_coords"]["slot"])
    slot_atype = int(dyn_in["atype"]["slot"])
    slot_charge = int(dyn_in["charge_idx"]["slot"]) if "charge_idx" in dyn_in else -1
    slot_spin = int(dyn_in["spin_idx"]["slot"]) if "spin_idx" in dyn_in else -1
    slot_hvp = int(out_meta["hvp"]["slot"])
    hvp_is_f64 = out_meta["hvp"]["dtype"] == "float64"
    z_table_str = ", ".join(str(v) for v in z_to_type)

    read_hvp_loop = (
        f"""
    const unsigned char* p_h = {prefix}model_slot_ptr(ctx, {slot_hvp}u);
    for (int i = 0; i < n_atoms * 3; ++i) {{
        double hv = 0.0;
        std::memcpy(&hv, p_h + static_cast<std::size_t>(i) * sizeof(double), sizeof(double));
        out_hvp_ev_per_ang2[i] = hv;
    }}"""
        if hvp_is_f64
        else f"""
    const unsigned char* p_h = {prefix}model_slot_ptr(ctx, {slot_hvp}u);
    for (int i = 0; i < n_atoms * 3; ++i) {{
        float hv = 0.0f;
        std::memcpy(&hv, p_h + static_cast<std::size_t>(i) * sizeof(float), sizeof(float));
        out_hvp_ev_per_ang2[i] = static_cast<double>(hv);
    }}"""
    )

    if loaded.architecture == "dpa3":
        slot_nlist = int(dyn_in["nlist"]["slot"])
        slot_nlist_mask = int(dyn_in["nlist_mask"]["slot"])
        slot_fparam = int(dyn_in["fparam"]["slot"]) if "fparam" in dyn_in else -1
        e_sel = int(loaded.e_sel)
        return f"""
// Model-agnostic analytic HVP C ABI (DPA3 sorted padded nlist + tangent d_coords)
#include <algorithm>
#include <utility>

namespace gqc_mlip_hvp_bridge {{

static constexpr double kRcutAngstrom = {loaded.rcut:.17g};
static constexpr double kRcut2 = kRcutAngstrom * kRcutAngstrom;
static constexpr int kESel = {e_sel};
static constexpr int kChargeOffset = {loaded.charge_offset};
static constexpr int kMaxChargeBin = {loaded.max_charge_bin};
static constexpr int kMaxSpinBin = {loaded.max_spin_bin};
static constexpr int kZToType[{len(z_to_type)}] = {{ {z_table_str} }};

static inline int clamp_int(int v, int lo, int hi) noexcept {{
    return v < lo ? lo : (v > hi ? hi : v);
}}

}}  // namespace gqc_mlip_hvp_bridge

extern "C" {{

void* mlip_hvp_create() {{
    return {prefix}model_create();
}}

void mlip_hvp_destroy(void* ctx) {{
    {prefix}model_destroy(ctx);
}}

std::size_t mlip_hvp_weights_bytes() {{
    return {prefix}model_weights_bytes();
}}

int mlip_hvp_load_weights(void* ctx, const unsigned char* blob, std::size_t nbytes) {{
    return {prefix}model_load_weights(ctx, blob, nbytes);
}}

double mlip_hvp_rcut_angstrom() {{
    return gqc_mlip_hvp_bridge::kRcutAngstrom;
}}

int mlip_hvp_supports_atomic_number(int atomic_number) {{
    if (atomic_number <= 0 || atomic_number >= {len(z_to_type)}) return 0;
    return gqc_mlip_hvp_bridge::kZToType[atomic_number] >= 0 ? 1 : 0;
}}

int mlip_hvp_thread_count() {{
    return static_cast<int>(generativeqc_tensor_cpu_resident::resident_thread_count());
}}

int mlip_hvp_eval(void* ctx, int n_atoms, const double* coords_ang,
                  const int* atomic_numbers, double charge, double multiplicity,
                  const double* tangent_ang, double* out_hvp_ev_per_ang2) {{
    if (!ctx || n_atoms <= 0 || !coords_ang || !atomic_numbers || !tangent_ang || !out_hvp_ev_per_ang2) {{
        return -1;
    }}
    std::vector<std::int64_t> atype(static_cast<std::size_t>(n_atoms));
    std::vector<float> coords_f32(static_cast<std::size_t>(n_atoms) * 3u);
    std::vector<float> tangent_f32(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_hvp_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_f32[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<float>(coords_ang[i * 3 + 0]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<float>(coords_ang[i * 3 + 1]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<float>(coords_ang[i * 3 + 2]);
        tangent_f32[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<float>(tangent_ang[i * 3 + 0]);
        tangent_f32[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<float>(tangent_ang[i * 3 + 1]);
        tangent_f32[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<float>(tangent_ang[i * 3 + 2]);
    }}

    const std::size_t total_slots = static_cast<std::size_t>(n_atoms) * static_cast<std::size_t>(gqc_mlip_hvp_bridge::kESel);
    std::vector<std::int64_t> nlist(total_slots, 0);
    std::vector<std::uint8_t> nlist_mask(total_slots, 0u);
    std::vector<std::pair<double, int>> row_nbors;
    row_nbors.reserve(static_cast<std::size_t>(n_atoms));
    for (int i = 0; i < n_atoms; ++i) {{
        row_nbors.clear();
        const double xi = coords_ang[i * 3 + 0];
        const double yi = coords_ang[i * 3 + 1];
        const double zi = coords_ang[i * 3 + 2];
        for (int j = 0; j < n_atoms; ++j) {{
            if (i == j) continue;
            const double dx = coords_ang[j * 3 + 0] - xi;
            const double dy = coords_ang[j * 3 + 1] - yi;
            const double dz = coords_ang[j * 3 + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < gqc_mlip_hvp_bridge::kRcut2) {{
                row_nbors.emplace_back(r2, j);
            }}
        }}
        std::sort(row_nbors.begin(), row_nbors.end());
        const int keep = std::min<int>(static_cast<int>(row_nbors.size()), gqc_mlip_hvp_bridge::kESel);
        const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(gqc_mlip_hvp_bridge::kESel);
        for (int k = 0; k < keep; ++k) {{
            nlist[base + static_cast<std::size_t>(k)] = static_cast<std::int64_t>(row_nbors[static_cast<std::size_t>(k)].second);
            nlist_mask[base + static_cast<std::size_t>(k)] = 1u;
        }}
    }}

    const std::int32_t syms[1] = {{ static_cast<std::int32_t>(n_atoms) }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 1u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_f32.data(), coords_f32.size() * sizeof(float));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_d_coords}u), tangent_f32.data(), tangent_f32.size() * sizeof(float));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist}u), nlist.data(), nlist.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist_mask}u), nlist_mask.data(), nlist_mask.size() * sizeof(std::uint8_t));

    if ({slot_charge} >= 0) {{
        const std::int64_t cbin = static_cast<std::int64_t>(
            gqc_mlip_hvp_bridge::clamp_int(
                static_cast<int>(std::llround(charge)) + gqc_mlip_hvp_bridge::kChargeOffset,
                0, gqc_mlip_hvp_bridge::kMaxChargeBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_charge})), &cbin, sizeof(cbin));
    }}
    if ({slot_spin} >= 0) {{
        const std::int64_t sbin = static_cast<std::int64_t>(
            gqc_mlip_hvp_bridge::clamp_int(
                static_cast<int>(std::llround(multiplicity)),
                0, gqc_mlip_hvp_bridge::kMaxSpinBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_spin})), &sbin, sizeof(sbin));
    }}
    if ({slot_fparam} >= 0) {{
        const float fp[2] = {{ static_cast<float>(charge), static_cast<float>(multiplicity) }};
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_fparam})), fp, sizeof(fp));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;
    {read_hvp_loop}
    return 0;
}}

}}  // extern "C"
"""

    slot_src = int(dyn_in["src_idx"]["slot"])
    slot_dst = int(dyn_in["dst_idx"]["slot"])
    slot_mask = int(dyn_in["edge_mask"]["slot"]) if "edge_mask" in dyn_in else -1
    return f"""
// Model-agnostic analytic HVP C ABI (directed neighbor graph + tangent d_coords)
namespace gqc_mlip_hvp_bridge {{

static constexpr double kRcutAngstrom = {loaded.rcut:.17g};
static constexpr double kRcut2 = kRcutAngstrom * kRcutAngstrom;
static constexpr int kChargeOffset = {loaded.charge_offset};
static constexpr int kMaxChargeBin = {loaded.max_charge_bin};
static constexpr int kMaxSpinBin = {loaded.max_spin_bin};
static constexpr int kZToType[{len(z_to_type)}] = {{ {z_table_str} }};

static inline int clamp_int(int v, int lo, int hi) noexcept {{
    return v < lo ? lo : (v > hi ? hi : v);
}}

}}  // namespace gqc_mlip_hvp_bridge

extern "C" {{

void* mlip_hvp_create() {{
    return {prefix}model_create();
}}

void mlip_hvp_destroy(void* ctx) {{
    {prefix}model_destroy(ctx);
}}

std::size_t mlip_hvp_weights_bytes() {{
    return {prefix}model_weights_bytes();
}}

int mlip_hvp_load_weights(void* ctx, const unsigned char* blob, std::size_t nbytes) {{
    return {prefix}model_load_weights(ctx, blob, nbytes);
}}

double mlip_hvp_rcut_angstrom() {{
    return gqc_mlip_hvp_bridge::kRcutAngstrom;
}}

int mlip_hvp_supports_atomic_number(int atomic_number) {{
    if (atomic_number <= 0 || atomic_number >= {len(z_to_type)}) return 0;
    return gqc_mlip_hvp_bridge::kZToType[atomic_number] >= 0 ? 1 : 0;
}}

int mlip_hvp_thread_count() {{
    return static_cast<int>(generativeqc_tensor_cpu_resident::resident_thread_count());
}}

int mlip_hvp_eval(void* ctx, int n_atoms, const double* coords_ang,
                  const int* atomic_numbers, double charge, double multiplicity,
                  const double* tangent_ang, double* out_hvp_ev_per_ang2) {{
    if (!ctx || n_atoms <= 0 || !coords_ang || !atomic_numbers || !tangent_ang || !out_hvp_ev_per_ang2) {{
        return -1;
    }}
    std::vector<std::int64_t> atype(static_cast<std::size_t>(n_atoms));
    std::vector<float> coords_f32(static_cast<std::size_t>(n_atoms) * 3u);
    std::vector<float> tangent_f32(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_hvp_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_f32[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<float>(coords_ang[i * 3 + 0]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<float>(coords_ang[i * 3 + 1]);
        coords_f32[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<float>(coords_ang[i * 3 + 2]);
        tangent_f32[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<float>(tangent_ang[i * 3 + 0]);
        tangent_f32[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<float>(tangent_ang[i * 3 + 1]);
        tangent_f32[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<float>(tangent_ang[i * 3 + 2]);
    }}

    std::vector<std::int64_t> src_idx;
    std::vector<std::int64_t> dst_idx;
    src_idx.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    dst_idx.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    for (int i = 0; i < n_atoms; ++i) {{
        const double xi = coords_ang[i * 3 + 0];
        const double yi = coords_ang[i * 3 + 1];
        const double zi = coords_ang[i * 3 + 2];
        for (int j = 0; j < n_atoms; ++j) {{
            if (i == j) continue;
            const double dx = coords_ang[j * 3 + 0] - xi;
            const double dy = coords_ang[j * 3 + 1] - yi;
            const double dz = coords_ang[j * 3 + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < gqc_mlip_hvp_bridge::kRcut2) {{
                src_idx.push_back(static_cast<std::int64_t>(j));
                dst_idx.push_back(static_cast<std::int64_t>(i));
            }}
        }}
    }}

    const std::int32_t syms[2] = {{
        static_cast<std::int32_t>(n_atoms),
        static_cast<std::int32_t>(src_idx.size())
    }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 2u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_f32.data(), coords_f32.size() * sizeof(float));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_d_coords}u), tangent_f32.data(), tangent_f32.size() * sizeof(float));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));

    if (!src_idx.empty()) {{
        std::memcpy({prefix}model_slot_ptr(ctx, {slot_src}u), src_idx.data(), src_idx.size() * sizeof(std::int64_t));
        std::memcpy({prefix}model_slot_ptr(ctx, {slot_dst}u), dst_idx.data(), dst_idx.size() * sizeof(std::int64_t));
        if ({slot_mask} >= 0) {{
            std::memset({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_mask})), 1, src_idx.size());
        }}
    }}
    if ({slot_charge} >= 0) {{
        const std::int64_t cbin = static_cast<std::int64_t>(
            gqc_mlip_hvp_bridge::clamp_int(
                static_cast<int>(std::llround(charge)) + gqc_mlip_hvp_bridge::kChargeOffset,
                0, gqc_mlip_hvp_bridge::kMaxChargeBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_charge})), &cbin, sizeof(cbin));
    }}
    if ({slot_spin} >= 0) {{
        const std::int64_t sbin = static_cast<std::int64_t>(
            gqc_mlip_hvp_bridge::clamp_int(
                static_cast<int>(std::llround(multiplicity)),
                0, gqc_mlip_hvp_bridge::kMaxSpinBin));
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_spin})), &sbin, sizeof(sbin));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;
    {read_hvp_loop}
    return 0;
}}

}}  // extern "C"
"""


def _write_weight_shards(
    out_dir: Path,
    weights_blob: bytes,
    *,
    shard_bytes: int,
) -> tuple[list[dict[str, typing.Any]], list[Path]]:
    """Split ``weights_blob`` into 1 or more SHA-256-verified binary shard files."""
    if shard_bytes <= 0 or len(weights_blob) <= shard_bytes:
        p = out_dir / "weights.bin"
        p.write_bytes(weights_blob)
        return (
            [
                {
                    "file": "weights.bin",
                    "bytes": len(weights_blob),
                    "sha256": hashlib.sha256(weights_blob).hexdigest(),
                }
            ],
            [p],
        )

    shards_meta: list[dict[str, typing.Any]] = []
    paths: list[Path] = []
    for idx, off in enumerate(range(0, len(weights_blob), shard_bytes)):
        chunk = weights_blob[off : off + shard_bytes]
        fname = f"weights-{idx:03d}.bin"
        p = out_dir / fname
        p.write_bytes(chunk)
        shards_meta.append(
            {
                "file": fname,
                "bytes": len(chunk),
                "sha256": hashlib.sha256(chunk).hexdigest(),
            }
        )
        paths.append(p)
    return shards_meta, paths


def compile_dpa4_wasm_bundle(
    cpp_path: Path,
    out_dir: Path,
    *,
    model_id: str,
    tensor_include_dir: Path,
    eigen_include_dir: Path | None = None,
    emxx: str = "em++",
    compiler_cache: str | None = "ccache",
    opt_level: str = "-O3",
    threaded: bool = False,
    pthread_pool_size: int = 4,
    exported_functions: typing.Sequence[str] | None = None,
    stem_override: str | None = None,
) -> tuple[Path, Path]:
    """Compile generated dynamic MLIP C++17 source into an ES-module WASM32 SIMD bundle.

    When ``threaded=True``, emits ``<model_id>_mt.mjs`` + ``<model_id>_mt.wasm``
    with Emscripten pthreads (``-pthread -sUSE_PTHREADS=1 -sSHARED_MEMORY=1``)
    and ``GENERATIVEQC_CPU_RESIDENT_THREADS`` enabled so Eigen GEMMs and large
    materialized TensorIR loops execute across the persistent worker thread pool.
    """
    base_stem = stem_override if stem_override is not None else model_id
    stem = f"{base_stem}_mt" if threaded else base_stem
    js_path = out_dir / f"{stem}.mjs"
    wasm_path = out_dir / f"{stem}.wasm"

    exported_fns = json.dumps(
        list(exported_functions)
        if exported_functions is not None
        else [
            "_malloc",
            "_free",
            "_mlip_create",
            "_mlip_destroy",
            "_mlip_weights_bytes",
            "_mlip_load_weights",
            "_mlip_rcut_angstrom",
            "_mlip_supports_atomic_number",
            "_mlip_thread_count",
            "_mlip_eval",
        ]
    )
    base_flags: list[str] = [
        "-std=c++17",
        opt_level,
        "-msimd128",
        "-fno-exceptions",
        "-I",
        str(tensor_include_dir),
    ]
    pool_n = max(1, min(16, int(pthread_pool_size))) if threaded else 1
    if threaded:
        base_flags.extend(
            [
                "-pthread",
                "-DGENERATIVEQC_CPU_RESIDENT_THREADS",
                # Spawn at most pool_n worker threads (+1 calling thread) so
                # synchronous calls never oversubscribe Emscripten's pthread pool.
                f"-DGENERATIVEQC_CPU_RESIDENT_MAX_THREADS={pool_n + 1}u",
            ]
        )
    if eigen_include_dir is not None:
        base_flags.extend(
            [
                "-DGENERATIVEQC_CPU_RESIDENT_USE_EIGEN",
                "-DEIGEN_NO_DEBUG",
                # Bound Eigen's alloca scratch so GEMM panels never overflow the
                # WASM linear stack (explicitly sized to 1 MiB below).
                "-DEIGEN_STACK_ALLOCATION_LIMIT=32768",
                "-I",
                str(eigen_include_dir),
            ]
        )
    initial_mem = 67108864 if threaded else 33554432
    link_flags: list[str] = [
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sALLOW_MEMORY_GROWTH=1",
        f"-sINITIAL_MEMORY={initial_mem}",
        # 2 GiB ceiling keeps large flexible molecules (90-150+ atoms) within
        # wasm32 browser limits while ALLOW_MEMORY_GROWTH only commits touched pages.
        "-sMAXIMUM_MEMORY=2147483648",
        "-sSTACK_SIZE=1048576",
        "-sENVIRONMENT=web,worker,node",
        f"-sEXPORTED_FUNCTIONS={exported_fns}",
        '-sEXPORTED_RUNTIME_METHODS=["HEAPU8","HEAP32","HEAPF64"]',
    ]
    if threaded:
        link_flags.extend(
            [
                "-pthread",
                "-sUSE_PTHREADS=1",
                "-sSHARED_MEMORY=1",
                f"-sPTHREAD_POOL_SIZE={pool_n}",
            ]
        )

    env = dict(os.environ)
    use_ccache = bool(compiler_cache and shutil.which(compiler_cache))
    # Binaryen's wasm-opt -O2/-O3 exhibits superlinear compile time on very large
    # single-function AOT graphs (e.g. 12-layer HARP E/F or analytic HVP > 2 MB C++).
    # Splitting compilation (-c at full Clang -O3 -msimd128, cacheable by ccache) from
    # linking (-O1, skipping quadratic wasm-opt while keeping full LLVM SIMD128 codegen)
    # preserves Eigen GEMM throughput while cutting link time from tens of minutes to seconds.
    large_aot = cpp_path.stat().st_size > 2_000_000
    if large_aot:
        obj_path = out_dir / f"{stem}.o"
        compile_cmd: list[str] = (
            [compiler_cache] if use_ccache and compiler_cache else []
        )
        compile_cmd.extend(
            [emxx, *base_flags, "-c", str(cpp_path), "-o", str(obj_path)]
        )
        link_cmd = [
            emxx,
            "-O1",
            "-msimd128",
            str(obj_path),
            "-o",
            str(js_path),
            *link_flags,
        ]
        try:
            subprocess.run(compile_cmd, check=True, env=env)
            subprocess.run(link_cmd, check=True, env=env)
        finally:
            obj_path.unlink(missing_ok=True)
    else:
        cmd: list[str] = [compiler_cache] if use_ccache and compiler_cache else []
        cmd.extend([emxx, *base_flags, str(cpp_path), "-o", str(js_path), *link_flags])
        subprocess.run(cmd, check=True, env=env)
    if not wasm_path.is_file():
        raise RuntimeError(f"Emscripten did not emit expected WASM binary {wasm_path}")
    return wasm_path, js_path


def export_traced_mlip_bundle(
    traced: TracedMlipProgram,
    loaded: LoadedDpa4Model,
    out_dir: str | Path,
    *,
    model_id: str,
    display_name: str | None = None,
    weight_storage_dtype: str = "float32",
    shard_mb: int = 16,
    compile_wasm: bool = False,
    compile_wasm_mt: bool = False,
    pthread_pool_size: int = 4,
    export_webgpu: bool = False,
    export_hvp: bool = False,
    tensor_include_dir: Path | None = None,
    eigen_include_dir: Path | None = None,
    emxx: str = "em++",
    compiler_cache: str | None = "ccache",
    huggingface_base_url: str | None = None,
    modelscope_base_url: str | None = None,
    source_repo: str = "deepmodelingcommunity/DPA4-OMol",
    license_id: str = "CC-BY-NC-4.0",
) -> Dpa4WasmArtifact:
    """Export any traced Array-API MLIP program to dynamic C++17, WASM (ST/MT), and WebGPU WGSL."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Dynamic MLIPs compute per-molecule arena sizes at runtime; use a generous
    # planner ceiling so large models (e.g. 19M-param DPA3/HARP) do not hit the
    # 256 MiB static CUDA default and iteratively strip direct-GEMM views.
    plan = plan_cuda(
        traced.program,
        cuda_target_info("sm_80"),
        max_bytes=4 * 1024**3,
        schedule=_DEFAULT_SCHEDULE,
    )

    core_bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
    )
    bridge_cpp = _build_molecular_bridge_cpp(
        loaded, core_bundle.manifest, prefix="gqc_"
    )
    full_cpp = core_bundle.cpp_source + "\n" + bridge_cpp
    cpp_path = target_dir / f"{model_id}.cpp"
    cpp_path.write_text(full_cpp, encoding="utf-8")

    shards_meta, shard_paths = _write_weight_shards(
        target_dir,
        core_bundle.weights_blob,
        shard_bytes=int(shard_mb) * 1024 * 1024 if shard_mb > 0 else 0,
    )

    resolved_tensor_inc = (
        tensor_include_dir
        if tensor_include_dir is not None
        else Path(__file__).resolve().parents[3] / "src" / "tensor"
    )

    wasm_path: Path | None = None
    js_glue_path: Path | None = None
    wasm_meta: dict[str, typing.Any] | None = None
    if compile_wasm:
        wasm_path, js_glue_path = compile_dpa4_wasm_bundle(
            cpp_path,
            target_dir,
            model_id=model_id,
            tensor_include_dir=resolved_tensor_inc,
            eigen_include_dir=eigen_include_dir,
            emxx=emxx,
            compiler_cache=compiler_cache,
            threaded=False,
        )
        wasm_bytes = wasm_path.read_bytes()
        js_bytes = js_glue_path.read_bytes()
        wasm_meta = {
            "file": wasm_path.name,
            "bytes": len(wasm_bytes),
            "sha256": hashlib.sha256(wasm_bytes).hexdigest(),
            "js_glue": js_glue_path.name,
            "js_bytes": len(js_bytes),
            "js_sha256": hashlib.sha256(js_bytes).hexdigest(),
        }

    wasm_mt_path: Path | None = None
    js_mt_glue_path: Path | None = None
    wasm_mt_meta: dict[str, typing.Any] | None = None
    if compile_wasm_mt:
        wasm_mt_path, js_mt_glue_path = compile_dpa4_wasm_bundle(
            cpp_path,
            target_dir,
            model_id=model_id,
            tensor_include_dir=resolved_tensor_inc,
            eigen_include_dir=eigen_include_dir,
            emxx=emxx,
            compiler_cache=compiler_cache,
            threaded=True,
            pthread_pool_size=pthread_pool_size,
        )
        mt_bytes = wasm_mt_path.read_bytes()
        mt_js_bytes = js_mt_glue_path.read_bytes()
        wasm_mt_meta = {
            "file": wasm_mt_path.name,
            "bytes": len(mt_bytes),
            "sha256": hashlib.sha256(mt_bytes).hexdigest(),
            "js_glue": js_mt_glue_path.name,
            "js_bytes": len(mt_js_bytes),
            "js_sha256": hashlib.sha256(mt_js_bytes).hexdigest(),
            "max_threads": max(1, min(16, int(pthread_pool_size))),
        }

    webgpu_plan_path: Path | None = None
    webgpu_wgsl_path: Path | None = None
    webgpu_meta: dict[str, typing.Any] | None = None
    if export_webgpu:
        gpu_bundle = pack_webgpu_dynamic_bundle(
            plan,
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            weight_storage_dtype=weight_storage_dtype,
            out_dir=target_dir,
        )
        webgpu_plan_path = target_dir / "webgpu_plan.json"
        webgpu_wgsl_path = target_dir / "kernels.wgsl"
        plan_bytes = webgpu_plan_path.read_bytes()
        wgsl_bytes = webgpu_wgsl_path.read_bytes()
        webgpu_meta = {
            "format": gpu_bundle.plan_json["format"],
            "plan_file": webgpu_plan_path.name,
            "plan_bytes": len(plan_bytes),
            "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            "wgsl_file": webgpu_wgsl_path.name,
            "wgsl_bytes": len(wgsl_bytes),
            "wgsl_sha256": hashlib.sha256(wgsl_bytes).hexdigest(),
            "shader_count": int(gpu_bundle.plan_json["shader_count"]),
            "gemm_dispatches": int(gpu_bundle.plan_json["gemm_dispatches"]),
            "scatter_dispatches": int(gpu_bundle.plan_json["scatter_dispatches"]),
            "max_storage_buffers": int(gpu_bundle.plan_json["max_storage_buffers"]),
            "max_workgroup_bytes": int(gpu_bundle.plan_json["max_workgroup_bytes"]),
        }

    hvp_cpp_path: Path | None = None
    hvp_wasm_path: Path | None = None
    hvp_js_glue_path: Path | None = None
    hvp_wasm_mt_path: Path | None = None
    hvp_js_mt_glue_path: Path | None = None
    hvp_webgpu_plan_path: Path | None = None
    hvp_webgpu_wgsl_path: Path | None = None
    hvp_meta: dict[str, typing.Any] | None = None
    if export_hvp:
        hvp_traced = build_hvp_program(traced)
        hvp_plan = plan_cuda(
            hvp_traced.program,
            cuda_target_info("sm_80"),
            max_bytes=4 * 1024**3,
            schedule=_DEFAULT_SCHEDULE,
        )
        shared_weights_layout = core_bundle.manifest["weights_bin"]
        hvp_cpp_core, hvp_core_manifest = emit_cpu_resident_dynamic_source(
            hvp_plan,
            dynamic_axes=hvp_traced.dynamic_axes,
            symbol_order=hvp_traced.symbol_order,
            static_input_names=hvp_traced.weight_feeds.keys(),
            weight_storage_dtype=weight_storage_dtype,
            prefix="gqc_hvp_",
            shared_weights_layout=shared_weights_layout,
        )
        hvp_bridge_cpp = _build_molecular_hvp_bridge_cpp(
            loaded, hvp_core_manifest, prefix="gqc_hvp_"
        )
        hvp_cpp_path = target_dir / f"{model_id}_hvp.cpp"
        hvp_cpp_path.write_text(hvp_cpp_core + "\n" + hvp_bridge_cpp, encoding="utf-8")

        hvp_exported_fns = [
            "_malloc",
            "_free",
            "_mlip_hvp_create",
            "_mlip_hvp_destroy",
            "_mlip_hvp_weights_bytes",
            "_mlip_hvp_load_weights",
            "_mlip_hvp_rcut_angstrom",
            "_mlip_hvp_supports_atomic_number",
            "_mlip_hvp_thread_count",
            "_mlip_hvp_eval",
        ]
        hvp_wasm_meta: dict[str, typing.Any] | None = None
        if compile_wasm:
            hvp_wasm_path, hvp_js_glue_path = compile_dpa4_wasm_bundle(
                hvp_cpp_path,
                target_dir,
                model_id=model_id,
                stem_override=f"{model_id}_hvp",
                exported_functions=hvp_exported_fns,
                tensor_include_dir=resolved_tensor_inc,
                eigen_include_dir=eigen_include_dir,
                emxx=emxx,
                compiler_cache=compiler_cache,
                threaded=False,
            )
            hw_bytes = hvp_wasm_path.read_bytes()
            hjs_bytes = hvp_js_glue_path.read_bytes()
            hvp_wasm_meta = {
                "file": hvp_wasm_path.name,
                "bytes": len(hw_bytes),
                "sha256": hashlib.sha256(hw_bytes).hexdigest(),
                "js_glue": hvp_js_glue_path.name,
                "js_bytes": len(hjs_bytes),
                "js_sha256": hashlib.sha256(hjs_bytes).hexdigest(),
            }

        hvp_wasm_mt_meta: dict[str, typing.Any] | None = None
        if compile_wasm_mt:
            hvp_wasm_mt_path, hvp_js_mt_glue_path = compile_dpa4_wasm_bundle(
                hvp_cpp_path,
                target_dir,
                model_id=model_id,
                stem_override=f"{model_id}_hvp",
                exported_functions=hvp_exported_fns,
                tensor_include_dir=resolved_tensor_inc,
                eigen_include_dir=eigen_include_dir,
                emxx=emxx,
                compiler_cache=compiler_cache,
                threaded=True,
                pthread_pool_size=pthread_pool_size,
            )
            hmt_bytes = hvp_wasm_mt_path.read_bytes()
            hmt_js_bytes = hvp_js_mt_glue_path.read_bytes()
            hvp_wasm_mt_meta = {
                "file": hvp_wasm_mt_path.name,
                "bytes": len(hmt_bytes),
                "sha256": hashlib.sha256(hmt_bytes).hexdigest(),
                "js_glue": hvp_js_mt_glue_path.name,
                "js_bytes": len(hmt_js_bytes),
                "js_sha256": hashlib.sha256(hmt_js_bytes).hexdigest(),
                "max_threads": max(1, min(16, int(pthread_pool_size))),
            }

        hvp_webgpu_meta: dict[str, typing.Any] | None = None
        if export_webgpu:
            hvp_gpu_bundle = pack_webgpu_dynamic_bundle(
                hvp_plan,
                dynamic_axes=hvp_traced.dynamic_axes,
                symbol_order=hvp_traced.symbol_order,
                weight_feeds=hvp_traced.weight_feeds,
                weight_storage_dtype=weight_storage_dtype,
                shared_weights_layout=shared_weights_layout,
                out_dir=target_dir,
                wgsl_filename="hvp_kernels.wgsl",
                plan_filename="hvp_webgpu_plan.json",
            )
            hvp_webgpu_plan_path = target_dir / "hvp_webgpu_plan.json"
            hvp_webgpu_wgsl_path = target_dir / "hvp_kernels.wgsl"
            hp_bytes = hvp_webgpu_plan_path.read_bytes()
            hwgsl_bytes = hvp_webgpu_wgsl_path.read_bytes()
            hvp_webgpu_meta = {
                "format": hvp_gpu_bundle.plan_json["format"],
                "plan_file": hvp_webgpu_plan_path.name,
                "plan_bytes": len(hp_bytes),
                "plan_sha256": hashlib.sha256(hp_bytes).hexdigest(),
                "wgsl_file": hvp_webgpu_wgsl_path.name,
                "wgsl_bytes": len(hwgsl_bytes),
                "wgsl_sha256": hashlib.sha256(hwgsl_bytes).hexdigest(),
                "shader_count": int(hvp_gpu_bundle.plan_json["shader_count"]),
                "gemm_dispatches": int(hvp_gpu_bundle.plan_json["gemm_dispatches"]),
                "scatter_dispatches": int(
                    hvp_gpu_bundle.plan_json["scatter_dispatches"]
                ),
                "max_storage_buffers": int(
                    hvp_gpu_bundle.plan_json["max_storage_buffers"]
                ),
                "max_workgroup_bytes": int(
                    hvp_gpu_bundle.plan_json["max_workgroup_bytes"]
                ),
            }

        hvp_meta = {
            "format": "gqc-mlip-hvp-v1",
            "emitted_steps": int(hvp_core_manifest["emitted_steps"]),
            "gemm_steps": int(hvp_core_manifest["gemm_steps"]),
            "static_arena_bytes": int(hvp_core_manifest["static_arena_bytes"]),
            "wasm": hvp_wasm_meta,
            **({"wasm_mt": hvp_wasm_mt_meta} if hvp_wasm_mt_meta is not None else {}),
            **({"webgpu": hvp_webgpu_meta} if hvp_webgpu_meta is not None else {}),
        }

    mirrors: dict[str, str] = {}
    if huggingface_base_url:
        mirrors["huggingface"] = huggingface_base_url.rstrip("/")
    if modelscope_base_url:
        mirrors["modelscope"] = modelscope_base_url.rstrip("/")

    manifest: dict[str, typing.Any] = {
        "format": "gqc-mlip-wasm-v1",
        "model_id": model_id,
        "display_name": display_name or model_id,
        "architecture": loaded.architecture,
        "training_level": loaded.training_level,
        "license": license_id,
        "source_repo": source_repo,
        "rcut_angstrom": loaded.rcut,
        "charge_offset": loaded.charge_offset,
        "max_charge_bin": loaded.max_charge_bin,
        "max_spin_bin": loaded.max_spin_bin,
        "n_parameters": int(core_bundle.manifest["weights_bin"]["n_parameters"]),
        "weight_storage_dtype": weight_storage_dtype,
        "emitted_steps": int(core_bundle.manifest["emitted_steps"]),
        "gemm_steps": int(core_bundle.manifest["gemm_steps"]),
        "static_arena_bytes": int(core_bundle.manifest["static_arena_bytes"]),
        "elements": list(loaded.type_map),
        "weights": {
            "total_bytes": len(core_bundle.weights_blob),
            "sha256": core_bundle.manifest["weights_bin"]["sha256"],
            "shards": shards_meta,
        },
        "wasm": wasm_meta,
        "mirrors": mirrors,
    }
    if loaded.architecture == "dpa3":
        manifest["neighbor_layout"] = "dpa3_nlist"
        manifest["e_sel"] = int(loaded.e_sel)
        manifest["a_rcut_angstrom"] = float(loaded.a_rcut)
        manifest["a_sel"] = int(loaded.a_sel)
        manifest["numb_fparam"] = int(loaded.numb_fparam)
    if wasm_mt_meta is not None:
        manifest["wasm_mt"] = wasm_mt_meta
    if webgpu_meta is not None:
        manifest["webgpu"] = webgpu_meta
    if hvp_meta is not None:
        manifest["hvp"] = hvp_meta

    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return Dpa4WasmArtifact(
        out_dir=target_dir,
        manifest_path=manifest_path,
        cpp_path=cpp_path,
        wasm_path=wasm_path,
        js_glue_path=js_glue_path,
        weight_shard_paths=tuple(shard_paths),
        manifest=manifest,
        wasm_mt_path=wasm_mt_path,
        js_mt_glue_path=js_mt_glue_path,
        webgpu_plan_path=webgpu_plan_path,
        webgpu_wgsl_path=webgpu_wgsl_path,
        hvp_cpp_path=hvp_cpp_path,
        hvp_wasm_path=hvp_wasm_path,
        hvp_js_glue_path=hvp_js_glue_path,
        hvp_wasm_mt_path=hvp_wasm_mt_path,
        hvp_js_mt_glue_path=hvp_js_mt_glue_path,
        hvp_webgpu_plan_path=hvp_webgpu_plan_path,
        hvp_webgpu_wgsl_path=hvp_webgpu_wgsl_path,
    )


def export_dpa3_checkpoint(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    display_name: str | None = None,
    training_level: str = "wB97X/6-31G(d) (HORM Transition1x)",
    weight_storage_dtype: str = "float16",
    shard_mb: int = 16,
    compile_wasm: bool = False,
    compile_wasm_mt: bool = False,
    pthread_pool_size: int = 4,
    export_webgpu: bool = False,
    export_hvp: bool = False,
    tensor_include_dir: Path | None = None,
    eigen_include_dir: Path | None = None,
    emxx: str = "em++",
    compiler_cache: str | None = "ccache",
    huggingface_base_url: str | None = None,
    modelscope_base_url: str | None = None,
    source_repo: str = "jinzhezenggroup/HARP",
    license_id: str = "LGPL-3.0-or-later",
) -> Dpa4WasmArtifact:
    """End-to-end export of a DPA3 (e.g. HARP) checkpoint to dynamic C++17 + weights + WASM/WebGPU."""
    loaded = load_dpa3_dpmodel(checkpoint_path, training_level=training_level)
    traced = trace_dpa3_model(loaded)
    return export_traced_mlip_bundle(
        traced,
        loaded,
        out_dir,
        model_id=model_id,
        display_name=display_name,
        weight_storage_dtype=weight_storage_dtype,
        shard_mb=shard_mb,
        compile_wasm=compile_wasm,
        compile_wasm_mt=compile_wasm_mt,
        pthread_pool_size=pthread_pool_size,
        export_webgpu=export_webgpu,
        export_hvp=export_hvp,
        tensor_include_dir=tensor_include_dir,
        eigen_include_dir=eigen_include_dir,
        emxx=emxx,
        compiler_cache=compiler_cache,
        huggingface_base_url=huggingface_base_url,
        modelscope_base_url=modelscope_base_url,
        source_repo=source_repo,
        license_id=license_id,
    )


def export_dpa4_checkpoint(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    display_name: str | None = None,
    weight_storage_dtype: str = "float32",
    shard_mb: int = 16,
    compile_wasm: bool = False,
    compile_wasm_mt: bool = False,
    pthread_pool_size: int = 4,
    export_webgpu: bool = False,
    export_hvp: bool = False,
    tensor_include_dir: Path | None = None,
    eigen_include_dir: Path | None = None,
    emxx: str = "em++",
    compiler_cache: str | None = "ccache",
    huggingface_base_url: str | None = None,
    modelscope_base_url: str | None = None,
    source_repo: str = "deepmodelingcommunity/DPA4-OMol",
    license_id: str = "CC-BY-NC-4.0",
    trust_checkpoint: bool = False,
) -> Dpa4WasmArtifact:
    """End-to-end export of a DPA4 OMol25 checkpoint to dynamic C++17 + weights + WASM/WebGPU."""
    loaded = load_dpa4_dpmodel(checkpoint_path, trust_checkpoint=trust_checkpoint)
    traced = trace_dpa4_model(loaded)
    return export_traced_mlip_bundle(
        traced,
        loaded,
        out_dir,
        model_id=model_id,
        display_name=display_name,
        weight_storage_dtype=weight_storage_dtype,
        shard_mb=shard_mb,
        compile_wasm=compile_wasm,
        compile_wasm_mt=compile_wasm_mt,
        pthread_pool_size=pthread_pool_size,
        export_webgpu=export_webgpu,
        export_hvp=export_hvp,
        tensor_include_dir=tensor_include_dir,
        eigen_include_dir=eigen_include_dir,
        emxx=emxx,
        compiler_cache=compiler_cache,
        huggingface_base_url=huggingface_base_url,
        modelscope_base_url=modelscope_base_url,
        source_repo=source_repo,
        license_id=license_id,
    )
