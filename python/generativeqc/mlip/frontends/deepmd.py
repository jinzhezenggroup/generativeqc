"""DeePMD DPA3 / DPA4 / DPA4C frontend for GenerativeQC's Array-API MLIP compiler.

Loads DeePMD checkpoints into pure Array-API ``deepmd.dpmodel`` modules, traces
them through :class:`~generativeqc.mlip.array_api_trace.ArrayApiTracer`, and
registers the ``"dpa4c"``, ``"dpa4"``, and ``"dpa3"`` frontends with
:mod:`generativeqc.mlip.spec`.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import pickle
import typing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from generativeqc_compiler.array_api.array import SymbolicArray
from generativeqc_compiler.tensor import (
    Program,
    ad_program,
    optimize,
    transpose_program,
)
from generativeqc_compiler.tensor import ir as tensor_ir

from ..array_api_trace import (
    _TRACE_PATCH_LOCK,
    ArrayApiTracer,
    TracedMlipProgram,
    _DeferredIntGather,
    build_edge_energy_and_grad_program,
    build_energy_and_forces_program,
    tabulate_1d_subprogram,
)
from ..spec import MlipModelSpec, register_mlip_frontend
from ..wasm_export import MlipWasmArtifact, export_traced_mlip_bundle


@dataclass(frozen=True)
class LoadedDpa4Model(MlipModelSpec):
    """Deserialized pure Array-API DeePMD model with architecture metadata."""

    dp_model: typing.Any = None
    torch_oracle: typing.Any | None = None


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
    try:
        ng_seg: object | None = importlib.import_module(
            "deepmd.dpmodel.utils.neighbor_graph.segment"
        )
    except ImportError:
        ng_seg = None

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

        patch_mods: list[object] = [
            dp_aa,
            d4_mod,
            d4_ec,
            d4_emb,
            d4_blk,
            d4_att,
            d4_so2,
        ]
        if ng_seg is not None:
            patch_mods.append(ng_seg)
        for mod in patch_mods:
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


def trace_dpa4c_model(
    loaded: LoadedDpa4Model,
    *,
    species: typing.Sequence[str] | None = None,
    charge_spin: tuple[float, float] | None = None,
    tabulate_radial: bool = True,
    spline_step: float = 0.01,
    differentiate_wrt: str = "edge_vec",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> TracedMlipProgram:
    """Trace a loaded DPA4C model through Array API + optional 1D Hermite tabulation + TensorIR AD.

    Parameters
    ----------
    loaded
        Deserialized ``LoadedDpa4Model`` with ``architecture == "dpa4c"``.
    species
        Optional ordered subset of element symbols (e.g. ``("O", "H")``) to
        specialize static per-type and ordered-pair tables for compact, fast MD
        deployment. ``None`` keeps the full checkpoint ``type_map``.
    charge_spin
        Fixed ``(total_charge, spin_multiplicity)`` condition baked into the
        ordered-pair and center-type tables. Defaults to the descriptor's
        ``default_chg_spin`` (or ``(0.0, 1.0)``) when charge/spin conditioning
        is enabled.
    tabulate_radial
        When True (default), automatically tabulate the 1D scalar radial trunk
        ``r -> [envelope(r), radial(r), modes(r)]`` via TensorIR forward-mode AD
        into a single generic ``cubic_spline_1d`` table with spacing
        ``spline_step`` Å (matching FP32 accuracy to ~1e-6 while eliminating
        per-edge SwiGLU MLP evaluation).
    spline_step
        Uniform grid spacing in Å for 1D radial spline tabulation.
    differentiate_wrt
        ``"edge_vec"`` (default, for periodic MD/CUDA with exact forces,
        per-atom energies, and periodic virial) or ``"coords"`` (for molecule
        Web/WASM/WebGPU evaluation).
    """
    if loaded.architecture != "dpa4c":
        raise ValueError(
            f"trace_dpa4c_model requires architecture='dpa4c', got {loaded.architecture!r}"
        )
    if differentiate_wrt not in ("edge_vec", "coords"):
        raise ValueError(
            f"differentiate_wrt must be 'edge_vec' or 'coords', got {differentiate_wrt!r}"
        )

    dp_aa: typing.Any = importlib.import_module("deepmd.dpmodel.array_api")
    ng_seg: typing.Any = importlib.import_module(
        "deepmd.dpmodel.utils.neighbor_graph.segment"
    )

    if hasattr(loaded.dp_model.atomic_model, "fold_vacuum_reference"):
        loaded.dp_model.atomic_model.fold_vacuum_reference()
    desc = loaded.dp_model.atomic_model.descriptor
    fitting = loaded.dp_model.atomic_model.fitting_net
    n_blocks = int(getattr(desc, "n_blocks", 1))
    if getattr(desc, "spin", None) is not None:
        raise NotImplementedError(
            "trace_dpa4c_model does not yet support native per-atom spin"
        )

    full_type_map = tuple(loaded.type_map)
    if species is not None:
        active_indices = []
        for sym in species:
            if sym not in full_type_map:
                raise ValueError(f"species {sym!r} not in checkpoint type_map")
            active_indices.append(full_type_map.index(sym))
        active_idx_np = np.asarray(active_indices, dtype=np.int64)
        n_active = len(active_indices)
    else:
        active_idx_np = np.arange(len(full_type_map), dtype=np.int64)
        n_active = len(full_type_map)

    # 1. Pre-evaluate static per-type and ordered-pair FiLM tables in pure NumPy
    #    using the descriptor's exact dpmodel equations (folding fixed charge/spin).
    full_type_emb = np.asarray(desc.type_embedding.call(), dtype=np.float32)  # (T+1, C)
    type_shift_np: np.ndarray | None = None
    pair_hidden_bias_np: np.ndarray | None = None
    if desc.charge_spin_embedding is not None:
        cs_vals = (
            charge_spin
            if charge_spin is not None
            else (
                tuple(float(v) for v in desc.default_chg_spin)
                if desc.default_chg_spin is not None
                else (0.0, 1.0)
            )
        )
        cs_arr = np.asarray([[cs_vals[0], cs_vals[1]]], dtype=np.float32)
        ts, phb = desc.charge_spin_embedding.call(cs_arr)
        type_shift_np = np.asarray(ts[0], dtype=np.float32)
        pair_hidden_bias_np = np.asarray(phb[0], dtype=np.float32)

    # Extract active-species center type embedding (including frame condition shift).
    active_type_emb = full_type_emb[active_idx_np].copy()  # (P, C)
    if type_shift_np is not None:
        active_type_emb_center = (active_type_emb + type_shift_np[None, :]).astype(
            np.float32
        )
    else:
        active_type_emb_center = active_type_emb

    # Evaluate OrderedPairFiLM on the active (P, P) ordered pairs.
    scale_full, shift_full, mixing_full, _, _ = desc.pair_film.call(
        active_type_emb,
        hidden_bias=pair_hidden_bias_np,
    )
    pair_scale_np = np.ascontiguousarray(
        np.asarray(scale_full, dtype=np.float32).reshape(
            n_active, n_active, desc.channels
        )
    )
    pair_shift_np = np.ascontiguousarray(
        np.asarray(shift_full, dtype=np.float32).reshape(
            n_active, n_active, desc.channels
        )
    )
    pair_mixing_np: np.ndarray | None = None
    if mixing_full is not None and desc.radial_modes > 0:
        pair_mixing_np = np.ascontiguousarray(
            np.asarray(mixing_full, dtype=np.float32).reshape(
                n_active, n_active, desc.channels, desc.radial_modes
            )
        )

    out_bias_full = np.asarray(
        loaded.dp_model.atomic_model.out_bias[0, :, 0], dtype=np.float64
    )
    active_out_bias_np = np.ascontiguousarray(out_bias_full[active_idx_np])

    # 2. Optionally tabulate the 1D radial trunk r -> [env(r), radial(r), modes(r)]
    #    via pure TensorIR forward-mode AD (exact Cubic Hermite spline table).
    spline_coeffs_np: np.ndarray | None = None
    lower_frac = Fraction(0)
    inv_step_frac = Fraction(1)
    if tabulate_radial:

        def _radial_trunk_1d(tr: ArrayApiTracer, r_1d: SymbolicArray) -> SymbolicArray:
            r_col = tr.reshape(r_1d, (int(r_1d.shape[0]), 1))
            env_1 = desc.evaluate_cutoff_envelope(r_col)
            rb = desc.radial_basis.call(r_col)
            rh = desc.radial_embedding.call_hidden(rb)
            rad = desc.radial_embedding.call_output(rh)
            parts = [env_1, rad]
            if desc.radial_mode_head is not None and desc.radial_modes > 0:
                parts.append(desc.radial_mode_head(rh))
            if n_blocks > 1:
                for be in getattr(desc, "block_envelopes", ()):
                    parts.append(be.call(r_col))
            return tr.concat(tuple(parts), axis=-1)

        spline_coeffs_np, lower_frac, inv_step_frac = tabulate_1d_subprogram(
            _radial_trunk_1d,
            lower=0.0,
            upper=float(desc.rcut),
            step=float(spline_step),
            dtype="float32",
            lower_eval_eps=float(desc._EPS),
        )

    # 3. Trace the complete DPA4C forward graph via ArrayApiTracer.
    tracer = ArrayApiTracer(weight_min_elements=1)
    n_tr = int(trace_n_atoms)
    e_tr = int(trace_n_edges)

    if differentiate_wrt == "edge_vec":
        edge_vec = tracer.register_input(
            "edge_vec", (e_tr, 3), dtype="float32", differentiable=True
        )
        dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
        src_idx = (
            tracer.register_input("src_idx", (e_tr,), dtype="int64")
            if n_blocks > 1
            else None
        )
        dst_type = tracer.register_input("dst_type", (n_tr,), dtype="int64")
        dst_type_e = tracer.register_input("dst_type_e", (e_tr,), dtype="int64")
        src_type_e = tracer.register_input("src_type_e", (e_tr,), dtype="int64")
        edge_mask: SymbolicArray | None = None
        atype_node = dst_type
    else:
        coords = tracer.register_input(
            "coords", (n_tr, 3), dtype="float32", differentiable=True
        )
        atype_node = tracer.register_input("atype", (n_tr,), dtype="int64")
        src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
        dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
        dst_type_e = tracer.register_input("dst_type_e", (e_tr,), dtype="int64")
        src_type_e = tracer.register_input("src_type_e", (e_tr,), dtype="int64")
        edge_mask = tracer.register_input("edge_mask", (e_tr,), dtype="bool")

    with _TRACE_PATCH_LOCK, tracer.activate():
        orig_aa_add = dp_aa.xp_add_at
        orig_seg_add = ng_seg.xp_add_at

        def _add_at(x: object, indices: object, values: object) -> object:
            if isinstance(x, SymbolicArray) or isinstance(values, SymbolicArray):
                return tracer.scatter_add(x, indices, values, axis=0)
            return orig_aa_add(x, indices, values)

        dp_aa.xp_add_at = _add_at
        ng_seg.xp_add_at = _add_at
        try:
            if differentiate_wrt == "coords":
                edge_vec = tracer.subtract(
                    tracer.take(coords, src_idx, axis=0),
                    tracer.take(coords, dst_idx, axis=0),
                )

            # Regularized distance & direction (matching DescrptDPA4C.build_edge_features).
            eps_sq = float(desc._EPS) * float(desc._EPS)
            dist_sq = tracer.sum(
                tracer.multiply(edge_vec, edge_vec), axis=-1, keepdims=True
            )
            distance = tracer.sqrt(tracer.add(dist_sq, eps_sq))  # (E, 1)
            direction = tracer.divide(edge_vec, distance)  # (E, 3)
            mask_f = (
                tracer.astype(tracer.reshape(edge_mask, (e_tr, 1)), "float32")
                if edge_mask is not None
                else None
            )

            # Radial trunk: either generic cubic_spline_1d or raw SwiGLU MLP.
            if spline_coeffs_np is not None:
                r_1d = tracer.reshape(distance, (e_tr,))
                spline_tbl = tracer.asarray(spline_coeffs_np, dtype="float32")
                spl = tracer.cubic_spline_1d(
                    r_1d,
                    spline_tbl,
                    lower=lower_frac,
                    inv_step=inv_step_frac,
                    deriv=0,
                )  # (E, 1 + C + R)
                env_raw = spl[:, :1]
                off_spl = 1
                radial = spl[:, off_spl : off_spl + desc.channels]
                off_spl += desc.channels
                modes = None
                if desc.radial_modes > 0:
                    modes = spl[:, off_spl : off_spl + desc.radial_modes]
                    off_spl += desc.radial_modes
                block_envs_raw: list[SymbolicArray] = []
                if n_blocks > 1:
                    for b_i in range(len(getattr(desc, "block_envelopes", ()))):
                        block_envs_raw.append(
                            tracer.reshape(
                                spl[:, off_spl + b_i : off_spl + b_i + 1], (e_tr,)
                            )
                        )
            else:
                env_raw = desc.evaluate_cutoff_envelope(distance)
                rb = desc.radial_basis.call(distance)
                rh = desc.radial_embedding.call_hidden(rb)
                radial = desc.radial_embedding.call_output(rh)
                modes = (
                    desc.radial_mode_head(rh)
                    if (desc.radial_mode_head is not None and desc.radial_modes > 0)
                    else None
                )
                block_envs_raw = (
                    [
                        tracer.reshape(be.call(distance), (e_tr,))
                        for be in getattr(desc, "block_envelopes", ())
                    ]
                    if n_blocks > 1
                    else []
                )

            envelope_col = (
                tracer.multiply(env_raw, mask_f) if mask_f is not None else env_raw
            )  # (E, 1)
            envelope_1d = tracer.reshape(envelope_col, (e_tr,))

            # Ordered-pair FiLM via 2D runtime_indexed_select(table[dst_type, src_type]).
            scale_tbl = tracer.asarray(pair_scale_np, dtype="float32")
            shift_tbl = tracer.asarray(pair_shift_np, dtype="float32")
            scale_e = tracer.indexed_select(
                scale_tbl, ((0, dst_type_e), (1, src_type_e))
            )  # (E, C)
            shift_e = tracer.indexed_select(
                shift_tbl, ((0, dst_type_e), (1, src_type_e))
            )  # (E, C)
            amplitude = tracer.add(tracer.multiply(radial, scale_e), shift_e)
            if pair_mixing_np is not None and modes is not None:
                mix_tbl = tracer.asarray(pair_mixing_np, dtype="float32")
                mix_e = tracer.indexed_select(
                    mix_tbl, ((0, dst_type_e), (1, src_type_e))
                )  # (E, C, R)
                mode_term = tracer.sum(
                    tracer.multiply(
                        mix_e, tracer.reshape(modes, (e_tr, 1, desc.radial_modes))
                    ),
                    axis=-1,
                )
                amplitude = tracer.add(amplitude, mode_term)

            amplitude = tracer.multiply(amplitude, envelope_col)  # (E, C)
            raw_basis = desc.build_angular_basis(direction)
            basis = (
                tracer.multiply(raw_basis, mask_f) if mask_f is not None else raw_basis
            )

            # Exact DescrptDPA4C moment aggregation & invariant readout.
            moments, divisors = desc.aggregate_moments(
                amplitude,
                basis,
                envelope_1d,
                None,
                None,
                dst_idx,
                n_tr,
            )
            center_type_tbl = tracer.asarray(active_type_emb_center, dtype="float32")
            center_type_emb = tracer.take(center_type_tbl, atype_node, axis=0)
            if n_blocks > 1:
                assert src_idx is not None
                mask_1d = (
                    tracer.reshape(mask_f, (e_tr,)) if mask_f is not None else None
                )
                orig_sig = getattr(dp_aa, "xp_sigmoid", None)

                def _safe_sig(x: object) -> object:
                    if isinstance(x, SymbolicArray):
                        return _stable_tracer_sigmoid(tracer, x)
                    return orig_sig(x) if orig_sig is not None else x

                if orig_sig is not None:
                    dp_aa.xp_sigmoid = _safe_sig
                try:
                    for att, b_env_raw in zip(
                        getattr(desc, "attentions", ()), block_envs_raw, strict=True
                    ):
                        b_env = (
                            tracer.multiply(b_env_raw, mask_1d)
                            if mask_1d is not None
                            else b_env_raw
                        )
                        inv_k = desc.build_invariant_descriptor(
                            moments, center_type_emb, divisors
                        )
                        sources = att.source_features(moments, inv_k)
                        centers = att.center_features(inv_k)
                        blk_amp, transport = att.call(
                            sources,
                            centers,
                            amplitude,
                            basis,
                            envelope_1d,
                            b_env,
                            src_idx,
                            dst_idx,
                        )
                        moments = desc.reduce_moments(
                            blk_amp,
                            basis,
                            envelope_1d,
                            dst_idx,
                            divisors,
                            moments,
                            transport,
                        )
                finally:
                    if orig_sig is not None:
                        dp_aa.xp_sigmoid = orig_sig
            descriptor = desc.build_invariant_descriptor(
                moments,
                center_type_emb,
                divisors,
            )

            # Exact DeePMD EnergyFittingNet + atomic reference energy bias.
            # When mixed_types=True with no exclude_types or fparam/aparam, invoke
            # the shared fitting network directly so no redundant padding `where`
            # guard forces transpose_program to duplicate the forward pass.
            if (
                bool(getattr(fitting, "mixed_types", False))
                and not getattr(fitting, "exclude_types", ())
                and int(getattr(fitting, "numb_fparam", 0)) == 0
                and int(getattr(fitting, "numb_aparam", 0)) == 0
                and getattr(fitting, "nets", None) is not None
            ):
                fit_raw = fitting.nets[0](descriptor)
                bias_atom_e = getattr(fitting, "bias_atom_e", None)
                if bias_atom_e is not None:
                    b_np = np.asarray(bias_atom_e, dtype=np.float32)
                    if b_np.ndim >= 2:
                        b_np = b_np[active_idx_np, 0]
                    elif b_np.ndim == 1 and b_np.shape[0] > 1:
                        b_np = b_np[active_idx_np]
                    if np.any(b_np != 0.0):
                        fit_raw = tracer.add(
                            fit_raw,
                            tracer.reshape(
                                tracer.take(
                                    tracer.asarray(b_np, dtype="float32"),
                                    atype_node,
                                    axis=0,
                                ),
                                (n_tr, 1),
                            ),
                        )
                ener_atom_f32 = tracer.reshape(fit_raw, (n_tr,))
            else:
                ckpt_type_node = tracer.take(
                    tracer.asarray(active_idx_np, dtype="int64"),
                    atype_node,
                    axis=0,
                )
                fit = fitting.call(
                    tracer.reshape(descriptor, (1, n_tr, -1)),
                    tracer.reshape(ckpt_type_node, (1, n_tr)),
                )
                ener_atom_f32 = tracer.reshape(fit["energy"], (n_tr,))
            out_bias = tracer.asarray(active_out_bias_np, dtype="float64")
            atom_bias = tracer.take(out_bias, atype_node, axis=0)
            atom_energy = tracer.add(tracer.astype(ener_atom_f32, "float64"), atom_bias)
            total_energy = tracer.sum(atom_energy, axis=0)
        finally:
            dp_aa.xp_add_at = orig_aa_add
            ng_seg.xp_add_at = orig_seg_add

    if differentiate_wrt == "edge_vec":
        edge_dyn_axes: dict[str, dict[int, str]] = {
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "dst_type": {0: "N"},
            "dst_type_e": {0: "E"},
            "src_type_e": {0: "E"},
            "edge_mask": {0: "E"},
        }
        edge_idx_targets: dict[str, str] = {"dst_idx": "N"}
        if n_blocks > 1:
            edge_dyn_axes["src_idx"] = {0: "E"}
            edge_idx_targets["src_idx"] = "N"
        return build_edge_energy_and_grad_program(
            total_energy,
            atom_energy_node=atom_energy,
            edge_vec_name="edge_vec",
            weight_feeds=tracer.weights,
            dynamic_axes=edge_dyn_axes,
            symbol_order=("N", "E"),
            index_target_symbols=edge_idx_targets,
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
            "dst_type_e": {0: "E"},
            "src_type_e": {0: "E"},
            "edge_mask": {0: "E"},
        },
        symbol_order=("N", "E"),
    )


def trace_dpa4_model(
    loaded: LoadedDpa4Model,
    *,
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> TracedMlipProgram:
    """Trace a loaded DPA4 (SeZM) or DPA4C model through Array API + TensorIR reverse-mode AD."""
    neighbor_graph_cls = importlib.import_module(
        "deepmd.dpmodel.utils.neighbor_graph"
    ).NeighborGraph

    if loaded.architecture == "dpa4c":
        return trace_dpa4c_model(
            loaded,
            differentiate_wrt="coords",
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )
    if loaded.architecture != "dpa4":
        raise NotImplementedError(
            f"trace_dpa4_model currently targets DPA4 (SeZM) and DPA4C, got {loaded.architecture!r}"
        )

    if hasattr(loaded.dp_model.atomic_model, "fold_vacuum_reference"):
        loaded.dp_model.atomic_model.fold_vacuum_reference()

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
        gf = loaded.dp_model.atomic_model.descriptor.call_graph(
            graph, atype, charge_spin=dummy_cs
        )
        desc = gf.invariant if hasattr(gf, "invariant") else gf[0]
        site_energy = (
            gf.site_energy
            if hasattr(gf, "site_energy")
            else (gf[2] if isinstance(gf, tuple) and len(gf) >= 3 else None)
        )
        fit = loaded.dp_model.atomic_model.fitting_net.call(
            tracer.reshape(desc, (1, n_tr, -1)),
            tracer.reshape(atype, (1, n_tr)),
        )
        ener_atom = tracer.reshape(fit["energy"], (n_tr,))
        if site_energy is not None:
            ener_atom = tracer.add(ener_atom, tracer.reshape(site_energy, (n_tr,)))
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


class _SparseIndexRows:
    """Lightweight Array API proxy exposing 1D int64 index rows without concat."""

    def __init__(self, rows: tuple[SymbolicArray, ...], ns: ArrayApiTracer) -> None:
        self._rows = rows
        self._ns = ns

    def __array_namespace__(self, api_version: str | None = None) -> ArrayApiTracer:
        return self._ns

    def __getitem__(self, key: object) -> SymbolicArray:
        idx = key[0] if isinstance(key, tuple) else key
        return self._rows[int(typing.cast("int", idx))]


def _trace_dpa3_sparse_checkpointed(
    loaded: LoadedDpa4Model,
    *,
    trace_n_atoms: int = 7,
    trace_n_edges: int = 29,
    trace_n_angles: int = 61,
) -> TracedMlipProgram:
    """Trace DPA3 (``se_repflow``) via sparse ``(N, E, A)`` + 12-layer gradient checkpointing.

    Combines two exact, zero-accuracy-loss memory optimizations:
    1. **Sparse ``(N, E, A)`` dynamic selection** (``use_dynamic_sel=True`` with
       ``sel_reduce_factor=1.0`` so normalization matches ``use_dynamic_sel=False``
       to FP32 machine epsilon): allocates edge and angle tensors only for active
       within-cutoff pairs/triplets instead of dense padded ``(N, e_sel)`` and
       ``(N, a_sel, a_sel)`` grids.
    2. **Per-layer causally-gated gradient checkpointing**: traces each RepFlow
       layer's forward and reverse VJP independently, prunes dead trailing
       edge/angle outputs, and gates every rematerialized layer input on a
       1-float static zero weight ``_w_chk_zero * stop_gradient(tanh(sum(bar_n)))``.
       Because ``_w_chk_zero`` is an external weight input (value ``0.0f``), full
       TensorIR ``optimize()`` folds all algebraic/CSE redundancies while remaining
       strictly unable to merge rematerialized layers back with the forward pass
       or hoist them before the preceding layer's backward completes.
    """
    desc = loaded.dp_model.atomic_model.descriptor
    repflows = desc.repflows
    fitting = loaded.dp_model.atomic_model.fitting_net
    n_tr = int(trace_n_atoms)
    e_tr = int(trace_n_edges)
    a_tr = int(trace_n_angles)
    e_sel = int(repflows.e_sel)
    a_sel = int(repflows.a_sel)

    dp_aa: typing.Any = importlib.import_module("deepmd.dpmodel.array_api")
    env_mod: typing.Any = importlib.import_module("deepmd.dpmodel.utils.env_mat")
    rf_mod: typing.Any = importlib.import_module("deepmd.dpmodel.descriptor.repflows")
    sg_mod: typing.Any = importlib.import_module("deepmd.dpmodel.utils.safe_gradient")
    net_mod: typing.Any = importlib.import_module("deepmd.dpmodel.utils.network")

    tracer = ArrayApiTracer(weight_min_elements=1)
    coords = tracer.register_input(
        "coords", (n_tr, 3), dtype="float32", differentiable=True
    )
    atype = tracer.register_input("atype", (n_tr,), dtype="int64")
    edge_i = tracer.register_input("edge_i", (e_tr,), dtype="int64")
    edge_j = tracer.register_input("edge_j", (e_tr,), dtype="int64")
    edge_mask = tracer.register_input("edge_mask", (e_tr,), dtype="float32")
    angle_n = tracer.register_input("angle_n", (a_tr,), dtype="int64")
    angle_eij = tracer.register_input("angle_eij", (a_tr,), dtype="int64")
    angle_eik = tracer.register_input("angle_eik", (a_tr,), dtype="int64")
    angle_mask = tracer.register_input("angle_mask", (a_tr,), dtype="float32")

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
    # 1-float static weight input (0.0f) for causal checkpoint gating under full optimize().
    chk_zero = tracer.register_input("_w_chk_zero", (), dtype="float32")

    with _TRACE_PATCH_LOCK, tracer.activate():
        saved: list[tuple[object, str, object]] = []

        def _save_set(obj: object, attr: str, value: object) -> None:
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, value)

        # Temporarily enable exact-equivalence dynamic_sel mode on repflows and layers.
        _save_set(repflows, "use_dynamic_sel", True)
        _save_set(repflows, "_use_static_dynamic_sel", True)
        _save_set(repflows, "sel_reduce_factor", 1.0)
        for layer in repflows.layers:
            _save_set(layer, "use_dynamic_sel", True)
            _save_set(layer, "_use_static_dynamic_sel", True)
            _save_set(layer, "sel_reduce_factor", 1.0)
            _save_set(layer, "dynamic_e_sel", layer.nnei)
            _save_set(layer, "dynamic_a_sel", layer.a_sel)

        orig_add_at = dp_aa.xp_add_at

        def _add_at_traced(x: object, indices: object, values: object) -> object:
            if isinstance(x, SymbolicArray) or isinstance(values, SymbolicArray):
                return tracer.scatter_add(x, indices, values, axis=0)
            return orig_add_at(x, indices, values)

        for mod in (dp_aa, net_mod, rf_mod):
            if hasattr(mod, "xp_add_at"):
                _save_set(mod, "xp_add_at", _add_at_traced)

        orig_xp_sig = getattr(dp_aa, "xp_sig", None)
        if orig_xp_sig is not None:

            def _xp_sig_traced(x: object) -> object:
                if isinstance(x, SymbolicArray):
                    return _stable_tracer_sigmoid(tracer, x)
                return orig_xp_sig(x)

            for mod in (dp_aa, net_mod):
                if hasattr(mod, "xp_sig"):
                    _save_set(mod, "xp_sig", _xp_sig_traced)

        silut_cache: dict[str, typing.Callable[[object], object]] = {}

        def _patch_act_attr(obj: object, attr: str, act_name: str | None) -> None:
            if not act_name:
                return
            low = act_name.lower()
            if low.startswith(("silut", "custom_silu")):
                if low not in silut_cache:
                    silut_cache[low] = _make_stable_silut(tracer, low)
                if hasattr(obj, attr):
                    _save_set(obj, attr, silut_cache[low])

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

        orig_get_act = net_mod.get_activation_fn

        def _get_act_traced(name: str) -> typing.Callable[[object], object]:
            low = name.lower()
            if low.startswith(("silut", "custom_silu")):
                if low not in silut_cache:
                    silut_cache[low] = _make_stable_silut(tracer, low)
                return silut_cache[low]
            return orig_get_act(name)

        _save_set(net_mod, "get_activation_fn", _get_act_traced)

        try:
            # --- Step A: Type & charge/spin node embedding ---
            type_embedding = desc.type_embedding.call()
            node_ebd_ext = tracer.reshape(
                tracer.take(type_embedding, atype, axis=0),
                (1, n_tr, int(desc.tebd_dim)),
            )
            assert isinstance(node_ebd_ext, SymbolicArray)
            if has_cs:
                assert charge_idx is not None and spin_idx is not None
                chg_ebd = tracer.take(desc.chg_embedding.call(), charge_idx, axis=0)
                spin_ebd = tracer.take(desc.spin_embedding.call(), spin_idx, axis=0)
                sys_cs_embd = desc.cs_activation_fn(
                    desc.mix_cs_mlp.call(tracer.concat((chg_ebd, spin_ebd), axis=-1))
                )
                node_ebd_ext = tracer.add(
                    node_ebd_ext, tracer.expand_dims(sys_cs_embd, axis=1)
                )

            # --- Step B: Sparse edge (E) & angle (A) environment ---
            em2 = tracer.expand_dims(edge_mask, axis=-1)
            inv_em2 = tracer.subtract(1.0, em2)
            diff = tracer.multiply(
                tracer.subtract(
                    tracer.take(coords, edge_j, axis=0),
                    tracer.take(coords, edge_i, axis=0),
                ),
                em2,
            )
            length = tracer.add(
                sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True),
                inv_em2,
            )
            prot = float(repflows.env_protection)
            denom = tracer.add(length, prot) if prot != 0.0 else length
            t0_s = tracer.divide(1.0, denom)
            t1_s = tracer.divide(diff, tracer.multiply(denom, denom))
            sw_fn = (
                env_mod.compute_exp_sw
                if repflows.use_exp_switch
                else env_mod.compute_smooth_weight
            )
            sw2 = tracer.multiply(
                sw_fn(length, float(repflows.e_rcut_smth), float(repflows.e_rcut)),
                em2,
            )
            dmatrix = tracer.multiply(tracer.concat((t0_s, t1_s), axis=-1), sw2)

            davg_np = np.asarray(repflows["davg"], dtype=np.float32)
            dstd_np = np.asarray(repflows["dstd"], dtype=np.float32)
            # DescrptBlockRepflows stores davg/dstd with shape (ntypes, e_sel, 4);
            # collapse the slot axis for edge-sparse (E, 4) dmatrix normalization.
            if davg_np.ndim == 3:
                if davg_np.shape[1] < 1 or davg_np.shape[2] != 4:
                    raise ValueError(
                        f"unexpected DPA3 repflows davg shape {davg_np.shape!r}"
                    )
                if davg_np.shape[1] > 1 and not np.all(davg_np == davg_np[:, :1, :]):
                    raise ValueError(
                        "sparse DPA3 tracing requires neighbor-slot-invariant davg"
                    )
                davg_np = davg_np[:, 0, :]
            if dstd_np.ndim == 3:
                if dstd_np.shape[1] < 1 or dstd_np.shape[2] != 4:
                    raise ValueError(
                        f"unexpected DPA3 repflows dstd shape {dstd_np.shape!r}"
                    )
                if dstd_np.shape[1] > 1 and not np.all(dstd_np == dstd_np[:, :1, :]):
                    raise ValueError(
                        "sparse DPA3 tracing requires neighbor-slot-invariant dstd"
                    )
                dstd_np = dstd_np[:, 0, :]
            if np.any(davg_np != 0.0):
                if float(np.min(davg_np)) == float(np.max(davg_np)):
                    dmatrix = tracer.subtract(dmatrix, float(davg_np.flat[0]))
                else:
                    davg_sym = tracer.asarray(davg_np, dtype="float32")
                    davg_node = tracer.take(davg_sym, atype, axis=0)
                    davg_edge = tracer.take(davg_node, edge_i, axis=0)
                    dmatrix = tracer.subtract(dmatrix, davg_edge)
            if float(np.min(dstd_np)) == float(np.max(dstd_np)):
                inv_std = float(1.0 / float(dstd_np.flat[0]))
                if inv_std != 1.0:
                    dmatrix = tracer.multiply(dmatrix, inv_std)
            else:
                dstd_sym = tracer.asarray(dstd_np, dtype="float32")
                dstd_node = tracer.take(dstd_sym, atype, axis=0)
                dstd_edge = tracer.take(dstd_node, edge_i, axis=0)
                dmatrix = tracer.divide(dmatrix, dstd_edge)

            sw = tracer.reshape(sw2, (e_tr,))
            assert isinstance(sw, SymbolicArray)
            if repflows.edge_init_use_dist:
                edge_input = sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True)
            else:
                edge_input = dmatrix[:, :1]
            h2 = dmatrix[:, 1:]

            a_sw_edge = tracer.reshape(
                tracer.multiply(
                    sw_fn(length, float(repflows.a_rcut_smth), float(repflows.a_rcut)),
                    em2,
                ),
                (e_tr,),
            )
            norm_e = tracer.divide(
                diff,
                tracer.add(
                    sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True), 1e-6
                ),
            )
            u_ij = tracer.take(norm_e, angle_eij, axis=0)
            u_ik = tracer.take(norm_e, angle_eik, axis=0)
            cos_a = tracer.multiply(
                tracer.sum(tracer.multiply(u_ij, u_ik), axis=-1, keepdims=True),
                1.0 - 1e-6,
            )
            am2 = tracer.expand_dims(angle_mask, axis=-1)
            angle_input = tracer.divide(
                tracer.multiply(cos_a, am2), float(math.sqrt(math.pi))
            )
            a_sw = tracer.multiply(
                tracer.multiply(
                    tracer.take(a_sw_edge, angle_eij, axis=0),
                    tracer.take(a_sw_edge, angle_eik, axis=0),
                ),
                angle_mask,
            )

            node0 = repflows.act(node_ebd_ext)
            if not repflows.edge_init_use_dist:
                edge0 = repflows.act(repflows.edge_embd(edge_input))
            else:
                edge0 = repflows.edge_embd(edge_input)
            angle0 = repflows.angle_embd(angle_input)

            stem_prog = optimize(
                Program(
                    {
                        "n0": node0.node,
                        "e0": edge0.node,
                        "a0": angle0.node,
                        "h2": h2.node,
                        "sw": sw.node,
                        "a_sw": a_sw.node,
                    }
                )
            )
            n_ext_prog = optimize(Program({"n_ext": node_ebd_ext.node}))

            # --- Step C: Per-layer forward & local VJP subgraphs ---
            edge_index = _SparseIndexRows((edge_i, edge_j), tracer)
            angle_index = _SparseIndexRows((angle_n, angle_eij, angle_eik), tracer)
            dummy_nlist = tracer.zeros((1, n_tr, e_sel), dtype="int64")
            dummy_mask = tracer.zeros((1, n_tr, e_sel), dtype="bool")
            dummy_amask = tracer.zeros((1, n_tr, a_sel), dtype="bool")

            in_n = tracer.register_input(
                "_chk_n",
                tuple(int(d) for d in node0.shape),
                dtype="float32",
                differentiable=True,
            )
            in_e = tracer.register_input(
                "_chk_e",
                tuple(int(d) for d in edge0.shape),
                dtype="float32",
                differentiable=True,
            )
            in_a = tracer.register_input(
                "_chk_a",
                tuple(int(d) for d in angle0.shape),
                dtype="float32",
                differentiable=True,
            )
            in_h2 = tracer.register_input(
                "_chk_h2",
                tuple(int(d) for d in h2.shape),
                dtype="float32",
                differentiable=True,
            )
            in_sw = tracer.register_input(
                "_chk_sw",
                tuple(int(d) for d in sw.shape),
                dtype="float32",
                differentiable=True,
            )
            in_asw = tracer.register_input(
                "_chk_asw",
                tuple(int(d) for d in a_sw.shape),
                dtype="float32",
                differentiable=True,
            )

            raw_layer_outs: list[dict[str, tensor_ir.Node]] = []
            for layer in repflows.layers:
                on, oe, oa = layer.call(
                    in_n,
                    in_e,
                    in_h2,
                    in_a,
                    dummy_nlist,
                    dummy_mask,
                    in_sw,
                    dummy_nlist,
                    dummy_amask,
                    in_asw,
                    edge_index=edge_index,
                    angle_index=angle_index,
                )
                raw_layer_outs.append(
                    {"out_n": on.node, "out_e": oe.node, "out_a": oa.node}
                )

            n_layers = len(repflows.layers)
            layer_fwds: list[Program] = []
            layer_vjps: list[
                tuple[Program, typing.Mapping[str, str], typing.Mapping[str, str]]
            ] = []
            # Walk backward to prune unused trailing edge/angle updates.
            needed_next: set[str] = {"out_n"}
            rev_fwds: list[Program] = []
            rev_vjps: list[
                tuple[Program, typing.Mapping[str, str], typing.Mapping[str, str]]
            ] = []
            for li in range(n_layers - 1, -1, -1):
                outs = {
                    k: raw_layer_outs[li][k]
                    for k in ("out_n", "out_e", "out_a")
                    if k in needed_next
                }
                lf = optimize(Program(outs))
                lf_in_names = {nd.attrs["name"] for nd in lf.nodes if nd.op == "input"}
                diff_in = tuple(
                    n
                    for n in (
                        "_chk_n",
                        "_chk_e",
                        "_chk_a",
                        "_chk_h2",
                        "_chk_sw",
                        "_chk_asw",
                    )
                    if n in lf_in_names
                )
                lv_rev = transpose_program(
                    lf,
                    tuple(outs.keys()),
                    inputs=diff_in,
                    allow_external_mask_where=True,
                    allow_comparison_where=True,
                )
                rev_fwds.append(lf)
                rev_vjps.append(
                    (optimize(lv_rev.program), lv_rev.input_map, lv_rev.output_map)
                )
                needed_next = {
                    out_k
                    for in_k, out_k in (
                        ("_chk_n", "out_n"),
                        ("_chk_e", "out_e"),
                        ("_chk_a", "out_a"),
                    )
                    if in_k in lf_in_names
                }
            layer_fwds = list(reversed(rev_fwds))
            layer_vjps = list(reversed(rev_vjps))

            # --- Step D: Fitting network + FP64 out_bias head ---
            head_in_next = tracer.register_input(
                "_chk_next",
                tuple(int(d) for d in node_ebd_ext.shape),
                dtype="float32",
                differentiable=False,
            )
            h_node = (
                tracer.concat((in_n, head_in_next), axis=-1)
                if desc.concat_output_tebd
                else in_n
            )
            fit = fitting.call(
                h_node,
                tracer.reshape(atype, (1, n_tr)),
                fparam=fparam,
            )
            ener_atom = tracer.astype(tracer.reshape(fit["energy"], (n_tr,)), "float64")
            out_bias_np = np.asarray(
                loaded.dp_model.atomic_model.out_bias[0, :, 0], dtype=np.float64
            )
            out_bias = tracer.asarray(out_bias_np, dtype="float64")
            atom_bias = tracer.take(out_bias, atype, axis=0)
            total_energy = tracer.sum(tracer.add(ener_atom, atom_bias), axis=0)
            head_prog = optimize(Program({"energy": total_energy.node}))
            head_rev = transpose_program(
                head_prog,
                ("energy",),
                inputs=("_chk_n",),
                allow_external_mask_where=True,
                allow_comparison_where=True,
            )
            head_vjp = optimize(head_rev.program)
        finally:
            for obj, attr, val in reversed(saved):
                setattr(obj, attr, val)

    # --- Step E: Stitch forward checkpoints -> head -> causally-gated reverse VJPs -> stem VJP ---
    canonical_inputs: dict[str, tensor_ir.Node] = {"_w_chk_zero": chk_zero.node}
    all_nodes: list[tensor_ir.Node] = []

    def _stitch(
        prog: Program, overrides: typing.Mapping[str, tensor_ir.Node]
    ) -> dict[str, tensor_ir.Node]:
        repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
        for nd in prog.nodes:
            if nd.op == "input":
                name = str(nd.attrs["name"])
                if name in overrides:
                    ov = overrides[name]
                    if ov.spec.indices != nd.spec.indices:
                        ov = tensor_ir.reshape(ov, nd.spec.indices)
                        all_nodes.append(ov)
                    repl[nd] = ov
                else:
                    if name not in canonical_inputs:
                        canonical_inputs[name] = nd
                    repl[nd] = canonical_inputs[name]
            elif nd.op == "constant":
                repl[nd] = nd
                all_nodes.append(nd)
            else:
                new_nd = ad_program._rebuild_node(
                    nd, tuple(repl[ch] for ch in nd.inputs)
                )
                repl[nd] = new_nd
                all_nodes.append(new_nd)
        return {k: repl[v] for k, v in prog.outputs.items()}

    def _zero_token(dep_node: tensor_ir.Node) -> tensor_ir.Node:
        sc = tensor_ir.reduce_sum(dep_node, tuple(range(len(dep_node.spec.indices))))
        th = tensor_ir.tanh(sc)
        sg = tensor_ir.stop_gradient(th)
        z0 = tensor_ir.multiply(sg, chk_zero.node)
        all_nodes.extend((sc, th, sg, z0))
        return z0

    def _gate_with(
        tensor_node: tensor_ir.Node | None, z0: tensor_ir.Node
    ) -> tensor_ir.Node | None:
        if tensor_node is None:
            return None
        zb = tensor_ir.broadcast(z0, tensor_node.spec.indices, ())
        gated = tensor_ir.add(tensor_node, zb)
        all_nodes.extend((zb, gated))
        return gated

    def _accum(
        acc: tensor_ir.Node | None, val: tensor_ir.Node | None
    ) -> tensor_ir.Node | None:
        if val is None:
            return acc
        if acc is None:
            return val
        if val.spec.indices != acc.spec.indices:
            val = tensor_ir.reshape(val, acc.spec.indices)
            all_nodes.append(val)
        nd = tensor_ir.add(acc, val)
        all_nodes.append(nd)
        return nd

    stem_out = _stitch(stem_prog, {})
    n_ext_node = _stitch(n_ext_prog, {})["n_ext"]

    ckpts: list[
        tuple[tensor_ir.Node | None, tensor_ir.Node | None, tensor_ir.Node | None]
    ] = [(stem_out["n0"], stem_out["e0"], stem_out["a0"])]
    cur_n: tensor_ir.Node | None = stem_out["n0"]
    cur_e: tensor_ir.Node | None = stem_out["e0"]
    cur_a: tensor_ir.Node | None = stem_out["a0"]
    for li, lf in enumerate(layer_fwds):
        ov: dict[str, tensor_ir.Node] = {
            "_chk_h2": stem_out["h2"],
            "_chk_sw": stem_out["sw"],
            "_chk_asw": stem_out["a_sw"],
        }
        if cur_n is not None:
            ov["_chk_n"] = cur_n
        if cur_e is not None:
            ov["_chk_e"] = cur_e
        if cur_a is not None:
            ov["_chk_a"] = cur_a
        out_l = _stitch(lf, ov)
        cur_n = out_l.get("out_n")
        cur_e = out_l.get("out_e")
        cur_a = out_l.get("out_a")
        if li < len(layer_fwds) - 1:
            ckpts.append((cur_n, cur_e, cur_a))

    assert cur_n is not None
    energy_node = _stitch(head_prog, {"_chk_n": cur_n, "_chk_next": n_ext_node})[
        "energy"
    ]
    head_seed_name = next(iter(head_rev.input_map))
    head_vjp_out = _stitch(head_vjp, {"_chk_n": cur_n, "_chk_next": n_ext_node})
    bar_n: tensor_ir.Node | None = head_vjp_out[
        next(g for g, o in head_rev.output_map.items() if o == "_chk_n")
    ]
    bar_e: tensor_ir.Node | None = None
    bar_a: tensor_ir.Node | None = None
    acc_h2: tensor_ir.Node | None = None
    acc_sw: tensor_ir.Node | None = None
    acc_asw: tensor_ir.Node | None = None

    for li in range(len(layer_fwds) - 1, -1, -1):
        lv_prog, in_map, out_map = layer_vjps[li]
        n_l, e_l, a_l = ckpts[li]
        assert bar_n is not None
        z0 = _zero_token(bar_n)
        gated_h2 = _gate_with(stem_out["h2"], z0)
        gated_sw = _gate_with(stem_out["sw"], z0)
        gated_asw = _gate_with(stem_out["a_sw"], z0)
        assert gated_h2 is not None and gated_sw is not None and gated_asw is not None
        ov = {
            "_chk_h2": gated_h2,
            "_chk_sw": gated_sw,
            "_chk_asw": gated_asw,
        }
        gated_n = _gate_with(n_l, z0)
        gated_e = _gate_with(e_l, z0)
        gated_a = _gate_with(a_l, z0)
        if gated_n is not None:
            ov["_chk_n"] = gated_n
        if gated_e is not None:
            ov["_chk_e"] = gated_e
        if gated_a is not None:
            ov["_chk_a"] = gated_a
        for gen_in, orig_out in in_map.items():
            if orig_out == "out_n":
                assert bar_n is not None
                ov[gen_in] = bar_n
            elif orig_out == "out_e":
                assert bar_e is not None
                ov[gen_in] = bar_e
            elif orig_out == "out_a":
                assert bar_a is not None
                ov[gen_in] = bar_a
        lv_out = _stitch(lv_prog, ov)
        by_orig = {orig: lv_out[gen] for gen, orig in out_map.items()}
        bar_n = by_orig.get("_chk_n")
        bar_e = by_orig.get("_chk_e")
        bar_a = by_orig.get("_chk_a")
        acc_h2 = _accum(acc_h2, by_orig.get("_chk_h2"))
        acc_sw = _accum(acc_sw, by_orig.get("_chk_sw"))
        acc_asw = _accum(acc_asw, by_orig.get("_chk_asw"))

    stem_bars = {
        "n0": bar_n,
        "e0": bar_e,
        "a0": bar_a,
        "h2": acc_h2,
        "sw": acc_sw,
        "a_sw": acc_asw,
    }
    stem_live_outs = tuple(k for k, v in stem_bars.items() if v is not None)
    stem_rev = transpose_program(
        stem_prog,
        stem_live_outs,
        inputs=("coords",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    stem_ov = {
        gen_in: typing.cast("tensor_ir.Node", stem_bars[orig_out])
        for gen_in, orig_out in stem_rev.input_map.items()
    }
    sv_out = _stitch(optimize(stem_rev.program), stem_ov)
    grad_coords = sv_out[
        next(g for g, o in stem_rev.output_map.items() if o == "coords")
    ]
    forces_node = tensor_ir.add(grad_coords, coefficients=(Fraction(-1),))
    all_nodes.append(forces_node)

    combined = optimize(
        Program(
            {"energy": energy_node, "forces": forces_node},
            tuple(dict.fromkeys((*canonical_inputs.values(), *all_nodes))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in tracer.weights.items() if k in live_inputs}
    if "_w_chk_zero" in live_inputs:
        feeds["_w_chk_zero"] = np.array(0.0, dtype=np.float32)
    if head_seed_name in live_inputs:
        feeds[head_seed_name] = np.array(1.0, dtype=np.float64)
    dyn_axes: dict[str, dict[int, str | tuple[str, int]]] = {
        "coords": {0: "N"},
        "atype": {0: "N"},
        "edge_i": {0: "E"},
        "edge_j": {0: "E"},
        "edge_mask": {0: "E"},
        "angle_n": {0: "A"},
        "angle_eij": {0: "A"},
        "angle_eik": {0: "A"},
        "angle_mask": {0: "A"},
    }
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes={k: dict(v) for k, v in dyn_axes.items() if k in live_inputs},
        symbol_order=("N", "E", "A"),
        seed_input_name=head_seed_name,
    )


def trace_dpa3_model(
    loaded: LoadedDpa4Model,
    *,
    trace_n_atoms: int = 7,
    sparse_checkpoint: bool = True,
    trace_n_edges: int = 29,
    trace_n_angles: int = 61,
) -> TracedMlipProgram:
    """Trace a loaded DPA3 (``se_repflow``) model through Array API + TensorIR reverse-mode AD.

    By default (``sparse_checkpoint=True``), traces the exact sparse ``(N, E, A)``
    dynamic-selection graph with per-layer causally-gated gradient checkpointing
    (5x-6x lower peak work_arena memory and up to 50x fewer angle FLOPs on small
    and medium molecules, enabling 200+ atoms on desktop WebGPU and 350+ atoms on
    4 GiB WASM-ST). Pass ``sparse_checkpoint=False`` to trace the legacy dense
    fixed-capacity ``N``-only neighbor-list graph.
    """
    if loaded.architecture != "dpa3":
        raise NotImplementedError(
            f"trace_dpa3_model requires architecture='dpa3', got {loaded.architecture!r}"
        )
    if sparse_checkpoint:
        return _trace_dpa3_sparse_checkpointed(
            loaded,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            trace_n_angles=trace_n_angles,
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
) -> MlipWasmArtifact:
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
) -> MlipWasmArtifact:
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


def _frontend_load_dpa4c(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    tabulate_radial: bool = True,
    spline_step: float = 0.01,
    differentiate_wrt: str = "edge_vec",
    trust_checkpoint: bool = False,
    **kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Frontend loader for DPA4C checkpoints."""
    del kwargs
    loaded = load_dpa4_dpmodel(source, trust_checkpoint=trust_checkpoint)
    traced = trace_dpa4c_model(
        loaded,
        species=species,
        tabulate_radial=tabulate_radial,
        spline_step=spline_step,
        differentiate_wrt=differentiate_wrt,
    )
    active_species = tuple(species) if species is not None else tuple(loaded.type_map)
    spec = MlipModelSpec(
        architecture=loaded.architecture,
        type_map=active_species,
        rcut=loaded.rcut,
        charge_offset=loaded.charge_offset,
        max_charge_bin=loaded.max_charge_bin,
        max_spin_bin=loaded.max_spin_bin,
        training_level=loaded.training_level,
    )
    return traced, spec


def _frontend_load_dpa4(
    source: str | Path,
    *,
    trust_checkpoint: bool = False,
    **kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Frontend loader for DPA4 / DPA4C molecular-coordinate checkpoints."""
    del kwargs
    loaded = load_dpa4_dpmodel(source, trust_checkpoint=trust_checkpoint)
    traced = trace_dpa4_model(loaded)
    return traced, loaded


def _frontend_load_dpa3(
    source: str | Path,
    *,
    training_level: str = "wB97X/6-31G(d) (HORM Transition1x)",
    **kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Frontend loader for DPA3 (se_repflow / HARP) checkpoints."""
    del kwargs
    loaded = load_dpa3_dpmodel(source, training_level=training_level)
    traced = trace_dpa3_model(loaded)
    return traced, loaded


register_mlip_frontend("dpa4c", _frontend_load_dpa4c)
register_mlip_frontend("dpa4", _frontend_load_dpa4)
register_mlip_frontend("dpa3", _frontend_load_dpa3)
