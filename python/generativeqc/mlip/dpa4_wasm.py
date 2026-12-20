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

    architecture: str  # "dpa4" or "dpa4c"
    dp_model: typing.Any
    type_map: tuple[str, ...]
    rcut: float
    charge_offset: int
    max_charge_bin: int
    max_spin_bin: int
    torch_oracle: typing.Any | None = None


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
    slot_src = int(dyn_in["src_idx"]["slot"])
    slot_dst = int(dyn_in["dst_idx"]["slot"])
    slot_mask = int(dyn_in["edge_mask"]["slot"]) if "edge_mask" in dyn_in else -1
    slot_charge = int(dyn_in["charge_idx"]["slot"]) if "charge_idx" in dyn_in else -1
    slot_spin = int(dyn_in["spin_idx"]["slot"]) if "spin_idx" in dyn_in else -1
    slot_energy = int(out_meta["energy"]["slot"])
    slot_forces = int(out_meta["forces"]["slot"])

    z_table_str = ", ".join(str(v) for v in z_to_type)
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
) -> tuple[Path, Path]:
    """Compile generated dynamic MLIP C++17 source into an ES-module WASM32 SIMD bundle.

    When ``threaded=True``, emits ``<model_id>_mt.mjs`` + ``<model_id>_mt.wasm``
    with Emscripten pthreads (``-pthread -sUSE_PTHREADS=1 -sSHARED_MEMORY=1``)
    and ``GENERATIVEQC_CPU_RESIDENT_THREADS`` enabled so Eigen GEMMs and large
    materialized TensorIR loops execute across the persistent worker thread pool.
    """
    stem = f"{model_id}_mt" if threaded else model_id
    js_path = out_dir / f"{stem}.mjs"
    wasm_path = out_dir / f"{stem}.wasm"

    exported_fns = json.dumps(
        [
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
    cmd: list[str] = []
    if compiler_cache and shutil.which(compiler_cache):
        cmd.append(compiler_cache)
    cmd.extend(
        [
            emxx,
            "-std=c++17",
            opt_level,
            "-msimd128",
            "-fno-exceptions",
            "-I",
            str(tensor_include_dir),
        ]
    )
    pool_n = max(1, min(16, int(pthread_pool_size))) if threaded else 1
    if threaded:
        cmd.extend(
            [
                "-pthread",
                "-DGENERATIVEQC_CPU_RESIDENT_THREADS",
                # Spawn at most pool_n worker threads (+1 calling thread) so
                # synchronous calls never oversubscribe Emscripten's pthread pool.
                f"-DGENERATIVEQC_CPU_RESIDENT_MAX_THREADS={pool_n + 1}u",
            ]
        )
    if eigen_include_dir is not None:
        cmd.extend(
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
    cmd.extend(
        [
            str(cpp_path),
            "-o",
            str(js_path),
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
    )
    if threaded:
        pool_n = max(1, min(16, int(pthread_pool_size)))
        cmd.extend(
            [
                "-sUSE_PTHREADS=1",
                "-sSHARED_MEMORY=1",
                f"-sPTHREAD_POOL_SIZE={pool_n}",
            ]
        )
    env = dict(os.environ)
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

    plan = plan_cuda(
        traced.program,
        cuda_target_info("sm_80"),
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
        "training_level": "wB97M-V/def2-TZVPD (OMol25-100M)",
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
    if wasm_mt_meta is not None:
        manifest["wasm_mt"] = wasm_mt_meta
    if webgpu_meta is not None:
        manifest["webgpu"] = webgpu_meta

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
        tensor_include_dir=tensor_include_dir,
        eigen_include_dir=eigen_include_dir,
        emxx=emxx,
        compiler_cache=compiler_cache,
        huggingface_base_url=huggingface_base_url,
        modelscope_base_url=modelscope_base_url,
        source_repo=source_repo,
        license_id=license_id,
    )
