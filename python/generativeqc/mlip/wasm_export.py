"""Model-agnostic dynamic C++17, WASM32 SIMD, WebGPU WGSL, and analytic HVP MLIP exporter.

Compiles any Array-API traced :class:`~generativeqc.mlip.array_api_trace.TracedMlipProgram`
and :class:`~generativeqc.mlip.spec.MlipModelSpec` into standalone dynamic C++17,
WASM (single- and multi-threaded), WebGPU WGSL, and shared external weight shards.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.webgpu_emit import pack_webgpu_dynamic_bundle

from .array_api_trace import TracedMlipProgram, build_hvp_program

if typing.TYPE_CHECKING:
    from .spec import MlipModelSpec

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
class MlipWasmArtifact:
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


Dpa4WasmArtifact = MlipWasmArtifact


def _c_float_type(dtype: str, label: str) -> str:
    """Map a manifest floating-point dtype name to its C++ scalar type."""
    if dtype == "float32":
        return "float"
    if dtype == "float64":
        return "double"
    raise ValueError(
        f"unsupported {label} dtype {dtype!r} for WASM bridge (expected float32 or float64)"
    )


def _c_mask_type_and_vals(dtype: str, label: str) -> tuple[str, str, str]:
    """Map a manifest mask dtype name to (C++ type, one_literal, zero_literal)."""
    if dtype == "float32":
        return ("float", "1.0f", "0.0f")
    if dtype == "float64":
        return ("double", "1.0", "0.0")
    if dtype == "bool":
        return ("std::uint8_t", "1u", "0u")
    raise ValueError(
        f"unsupported {label} dtype {dtype!r} for WASM bridge (expected float32, float64, or bool)"
    )


def _build_molecular_bridge_cpp(
    loaded: MlipModelSpec,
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
    coords_cty = _c_float_type(str(dyn_in["coords"]["dtype"]), "coords")
    slot_atype = int(dyn_in["atype"]["slot"])
    slot_charge = int(dyn_in["charge_idx"]["slot"]) if "charge_idx" in dyn_in else -1
    slot_spin = int(dyn_in["spin_idx"]["slot"]) if "spin_idx" in dyn_in else -1
    slot_energy = int(out_meta["energy"]["slot"])
    energy_cty = _c_float_type(str(out_meta["energy"]["dtype"]), "energy")
    slot_forces = int(out_meta["forces"]["slot"])
    forces_cty = _c_float_type(str(out_meta["forces"]["dtype"]), "forces")
    fparam_cty = (
        _c_float_type(str(dyn_in["fparam"]["dtype"]), "fparam")
        if "fparam" in dyn_in
        else "float"
    )

    read_energy_and_forces = f"""
    {energy_cty} energy_val = static_cast<{energy_cty}>(0);
    std::memcpy(&energy_val, {prefix}model_slot_ptr(ctx, {slot_energy}u), sizeof({energy_cty}));
    *out_energy_ev = static_cast<double>(energy_val);

    if (out_forces_ev_per_ang) {{
        const unsigned char* p_f = {prefix}model_slot_ptr(ctx, {slot_forces}u);
        for (int i = 0; i < n_atoms * 3; ++i) {{
            {forces_cty} fv = static_cast<{forces_cty}>(0);
            std::memcpy(&fv, p_f + static_cast<std::size_t>(i) * sizeof({forces_cty}), sizeof({forces_cty}));
            out_forces_ev_per_ang[i] = static_cast<double>(fv);
        }}
    }}"""

    z_table_str = ", ".join(str(v) for v in z_to_type)

    if loaded.architecture == "dpa3" and "edge_i" in dyn_in:
        slot_edge_i = int(dyn_in["edge_i"]["slot"])
        slot_edge_j = int(dyn_in["edge_j"]["slot"])
        slot_edge_mask = int(dyn_in["edge_mask"]["slot"])
        edge_mask_cty, edge_mask_one, edge_mask_zero = _c_mask_type_and_vals(
            str(dyn_in["edge_mask"]["dtype"]), "edge_mask"
        )
        slot_angle_n = int(dyn_in["angle_n"]["slot"]) if "angle_n" in dyn_in else -1
        slot_angle_eij = (
            int(dyn_in["angle_eij"]["slot"]) if "angle_eij" in dyn_in else -1
        )
        slot_angle_eik = (
            int(dyn_in["angle_eik"]["slot"]) if "angle_eik" in dyn_in else -1
        )
        slot_angle_mask = (
            int(dyn_in["angle_mask"]["slot"]) if "angle_mask" in dyn_in else -1
        )
        angle_mask_cty, angle_mask_one, angle_mask_zero = (
            _c_mask_type_and_vals(str(dyn_in["angle_mask"]["dtype"]), "angle_mask")
            if "angle_mask" in dyn_in
            else ("float", "1.0f", "0.0f")
        )
        slot_fparam = int(dyn_in["fparam"]["slot"]) if "fparam" in dyn_in else -1
        e_sel = int(loaded.e_sel)
        a_sel = int(loaded.a_sel)
        return f"""
// Model-agnostic molecular evaluation C ABI (DPA3 sparse (N, E, A) edges & angles)
#include <algorithm>
#include <utility>

namespace gqc_mlip_bridge {{

static constexpr double kRcutAngstrom = {loaded.rcut:.17g};
static constexpr double kRcut2 = kRcutAngstrom * kRcutAngstrom;
static constexpr double kARcutAngstrom = {loaded.a_rcut:.17g};
static constexpr double kARcut2 = kARcutAngstrom * kARcutAngstrom;
static constexpr int kESel = {e_sel};
static constexpr int kASel = {a_sel};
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
    std::vector<{coords_cty}> coords_buf(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 0]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 1]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 2]);
    }}

    // Build compact sparse directed edge list (E) and angle triplet list (A).
    std::vector<std::int64_t> edge_i;
    std::vector<std::int64_t> edge_j;
    std::vector<{edge_mask_cty}> edge_mask;
    std::vector<std::int64_t> angle_n;
    std::vector<std::int64_t> angle_eij;
    std::vector<std::int64_t> angle_eik;
    std::vector<{angle_mask_cty}> angle_mask;
    edge_i.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    edge_j.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    edge_mask.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    angle_n.reserve(static_cast<std::size_t>(n_atoms) * 64u);
    angle_eij.reserve(static_cast<std::size_t>(n_atoms) * 64u);
    angle_eik.reserve(static_cast<std::size_t>(n_atoms) * 64u);
    angle_mask.reserve(static_cast<std::size_t>(n_atoms) * 64u);

    std::vector<std::pair<double, int>> row_nbors;
    row_nbors.reserve(static_cast<std::size_t>(n_atoms));
    std::vector<std::int64_t> angle_edges;
    angle_edges.reserve(static_cast<std::size_t>(gqc_mlip_bridge::kASel));

    for (int i = 0; i < n_atoms; ++i) {{
        row_nbors.clear();
        angle_edges.clear();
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
        for (int k = 0; k < keep; ++k) {{
            const std::int64_t eidx = static_cast<std::int64_t>(edge_i.size());
            edge_i.push_back(static_cast<std::int64_t>(i));
            edge_j.push_back(static_cast<std::int64_t>(row_nbors[static_cast<std::size_t>(k)].second));
            edge_mask.push_back({edge_mask_one});
            if (k < gqc_mlip_bridge::kASel && row_nbors[static_cast<std::size_t>(k)].first < gqc_mlip_bridge::kARcut2) {{
                angle_edges.push_back(eidx);
            }}
        }}
        const std::size_t na = angle_edges.size();
        for (std::size_t p = 0; p < na; ++p) {{
            for (std::size_t q = 0; q < na; ++q) {{
                angle_n.push_back(static_cast<std::int64_t>(i));
                angle_eij.push_back(angle_edges[p]);
                angle_eik.push_back(angle_edges[q]);
                angle_mask.push_back({angle_mask_one});
            }}
        }}
    }}
    // Keep E >= 1 and A >= 1 with zero-masked sentinels for isolated/monatomic inputs.
    if (edge_i.empty()) {{
        edge_i.push_back(0);
        edge_j.push_back(0);
        edge_mask.push_back({edge_mask_zero});
    }}
    if (angle_n.empty()) {{
        angle_n.push_back(0);
        angle_eij.push_back(0);
        angle_eik.push_back(0);
        angle_mask.push_back({angle_mask_zero});
    }}

    const std::int32_t syms[3] = {{
        static_cast<std::int32_t>(n_atoms),
        static_cast<std::int32_t>(edge_i.size()),
        static_cast<std::int32_t>(angle_n.size())
    }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 3u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_buf.data(), coords_buf.size() * sizeof({coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_edge_i}u), edge_i.data(), edge_i.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_edge_j}u), edge_j.data(), edge_j.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_edge_mask}u), edge_mask.data(), edge_mask.size() * sizeof({edge_mask_cty}));
    if ({slot_angle_n} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_n})), angle_n.data(), angle_n.size() * sizeof(std::int64_t));
    }}
    if ({slot_angle_eij} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_eij})), angle_eij.data(), angle_eij.size() * sizeof(std::int64_t));
    }}
    if ({slot_angle_eik} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_eik})), angle_eik.data(), angle_eik.size() * sizeof(std::int64_t));
    }}
    if ({slot_angle_mask} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_mask})), angle_mask.data(), angle_mask.size() * sizeof({angle_mask_cty}));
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
    if ({slot_fparam} >= 0) {{
        const {fparam_cty} fp[2] = {{ static_cast<{fparam_cty}>(charge), static_cast<{fparam_cty}>(multiplicity) }};
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_fparam})), fp, sizeof(fp));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;
    {read_energy_and_forces}
    return 0;
}}

}}  // extern "C"
"""

    if loaded.architecture == "dpa3":
        slot_nlist = int(dyn_in["nlist"]["slot"])
        slot_nlist_mask = int(dyn_in["nlist_mask"]["slot"])
        nlist_mask_cty, nlist_mask_one, nlist_mask_zero = _c_mask_type_and_vals(
            str(dyn_in["nlist_mask"]["dtype"]), "nlist_mask"
        )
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
    std::vector<{coords_cty}> coords_buf(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 0]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 1]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 2]);
    }}

    // Build distance-sorted padded neighbor list (N x kESel), matching deepmd build_neighbor_list.
    const std::size_t total_slots = static_cast<std::size_t>(n_atoms) * static_cast<std::size_t>(gqc_mlip_bridge::kESel);
    std::vector<std::int64_t> nlist(total_slots, 0);
    std::vector<{nlist_mask_cty}> nlist_mask(total_slots, {nlist_mask_zero});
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
            nlist_mask[base + static_cast<std::size_t>(k)] = {nlist_mask_one};
        }}
    }}

    const std::int32_t syms[1] = {{ static_cast<std::int32_t>(n_atoms) }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 1u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_buf.data(), coords_buf.size() * sizeof({coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist}u), nlist.data(), nlist.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist_mask}u), nlist_mask.data(), nlist_mask.size() * sizeof({nlist_mask_cty}));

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
        const {fparam_cty} fp[2] = {{ static_cast<{fparam_cty}>(charge), static_cast<{fparam_cty}>(multiplicity) }};
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_fparam})), fp, sizeof(fp));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;
    {read_energy_and_forces}
    return 0;
}}

}}  // extern "C"
"""

    slot_src = int(dyn_in["src_idx"]["slot"])
    slot_dst = int(dyn_in["dst_idx"]["slot"])
    slot_dst_type_e = (
        int(dyn_in["dst_type_e"]["slot"]) if "dst_type_e" in dyn_in else -1
    )
    slot_src_type_e = (
        int(dyn_in["src_type_e"]["slot"]) if "src_type_e" in dyn_in else -1
    )
    slot_mask = int(dyn_in["edge_mask"]["slot"]) if "edge_mask" in dyn_in else -1
    edge_mask_cty, edge_mask_one, _ = (
        _c_mask_type_and_vals(str(dyn_in["edge_mask"]["dtype"]), "edge_mask")
        if "edge_mask" in dyn_in
        else ("std::uint8_t", "1u", "0u")
    )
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
    std::vector<{coords_cty}> coords_buf(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 0]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 1]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 2]);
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
    std::memcpy(p_coords, coords_buf.data(), coords_buf.size() * sizeof({coords_cty}));
    std::memcpy(p_atype, atype.data(), atype.size() * sizeof(std::int64_t));

    if (!src_idx.empty()) {{
        unsigned char* p_src = {prefix}model_slot_ptr(ctx, {slot_src}u);
        unsigned char* p_dst = {prefix}model_slot_ptr(ctx, {slot_dst}u);
        std::memcpy(p_src, src_idx.data(), src_idx.size() * sizeof(std::int64_t));
        std::memcpy(p_dst, dst_idx.data(), dst_idx.size() * sizeof(std::int64_t));
        if ({slot_dst_type_e} >= 0) {{
            std::vector<std::int64_t> dst_type_e(dst_idx.size());
            for (std::size_t e = 0; e < dst_idx.size(); ++e) {{
                dst_type_e[e] = atype[static_cast<std::size_t>(dst_idx[e])];
            }}
            std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_dst_type_e})), dst_type_e.data(), dst_type_e.size() * sizeof(std::int64_t));
        }}
        if ({slot_src_type_e} >= 0) {{
            std::vector<std::int64_t> src_type_e(src_idx.size());
            for (std::size_t e = 0; e < src_idx.size(); ++e) {{
                src_type_e[e] = atype[static_cast<std::size_t>(src_idx[e])];
            }}
            std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_src_type_e})), src_type_e.data(), src_type_e.size() * sizeof(std::int64_t));
        }}
        if ({slot_mask} >= 0) {{
            std::vector<{edge_mask_cty}> edge_mask_buf(src_idx.size(), {edge_mask_one});
            std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_mask})), edge_mask_buf.data(), edge_mask_buf.size() * sizeof({edge_mask_cty}));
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
    {read_energy_and_forces}
    return 0;
}}

}}  // extern "C"
"""


def _build_molecular_hvp_bridge_cpp(
    loaded: MlipModelSpec,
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
    coords_cty = _c_float_type(str(dyn_in["coords"]["dtype"]), "coords")
    slot_d_coords = int(dyn_in["d_coords"]["slot"])
    d_coords_cty = _c_float_type(str(dyn_in["d_coords"]["dtype"]), "d_coords")
    slot_atype = int(dyn_in["atype"]["slot"])
    slot_charge = int(dyn_in["charge_idx"]["slot"]) if "charge_idx" in dyn_in else -1
    slot_spin = int(dyn_in["spin_idx"]["slot"]) if "spin_idx" in dyn_in else -1
    slot_hvp = int(out_meta["hvp"]["slot"])
    hvp_cty = _c_float_type(str(out_meta["hvp"]["dtype"]), "hvp")
    fparam_cty = (
        _c_float_type(str(dyn_in["fparam"]["dtype"]), "fparam")
        if "fparam" in dyn_in
        else "float"
    )
    z_table_str = ", ".join(str(v) for v in z_to_type)

    read_hvp_loop = f"""
    const unsigned char* p_h = {prefix}model_slot_ptr(ctx, {slot_hvp}u);
    for (int i = 0; i < n_atoms * 3; ++i) {{
        {hvp_cty} hv = static_cast<{hvp_cty}>(0);
        std::memcpy(&hv, p_h + static_cast<std::size_t>(i) * sizeof({hvp_cty}), sizeof({hvp_cty}));
        out_hvp_ev_per_ang2[i] = static_cast<double>(hv);
    }}"""

    if loaded.architecture == "dpa3" and "edge_i" in dyn_in:
        slot_edge_i = int(dyn_in["edge_i"]["slot"])
        slot_edge_j = int(dyn_in["edge_j"]["slot"])
        slot_edge_mask = int(dyn_in["edge_mask"]["slot"])
        edge_mask_cty, edge_mask_one, edge_mask_zero = _c_mask_type_and_vals(
            str(dyn_in["edge_mask"]["dtype"]), "edge_mask"
        )
        slot_angle_n = int(dyn_in["angle_n"]["slot"]) if "angle_n" in dyn_in else -1
        slot_angle_eij = (
            int(dyn_in["angle_eij"]["slot"]) if "angle_eij" in dyn_in else -1
        )
        slot_angle_eik = (
            int(dyn_in["angle_eik"]["slot"]) if "angle_eik" in dyn_in else -1
        )
        slot_angle_mask = (
            int(dyn_in["angle_mask"]["slot"]) if "angle_mask" in dyn_in else -1
        )
        angle_mask_cty, angle_mask_one, angle_mask_zero = (
            _c_mask_type_and_vals(str(dyn_in["angle_mask"]["dtype"]), "angle_mask")
            if "angle_mask" in dyn_in
            else ("float", "1.0f", "0.0f")
        )
        slot_fparam = int(dyn_in["fparam"]["slot"]) if "fparam" in dyn_in else -1
        e_sel = int(loaded.e_sel)
        a_sel = int(loaded.a_sel)
        return f"""
// Model-agnostic analytic HVP C ABI (DPA3 sparse (N, E, A) + tangent d_coords)
#include <algorithm>
#include <utility>

namespace gqc_mlip_hvp_bridge {{

static constexpr double kRcutAngstrom = {loaded.rcut:.17g};
static constexpr double kRcut2 = kRcutAngstrom * kRcutAngstrom;
static constexpr double kARcutAngstrom = {loaded.a_rcut:.17g};
static constexpr double kARcut2 = kARcutAngstrom * kARcutAngstrom;
static constexpr int kESel = {e_sel};
static constexpr int kASel = {a_sel};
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
    std::vector<{coords_cty}> coords_buf(static_cast<std::size_t>(n_atoms) * 3u);
    std::vector<{d_coords_cty}> tangent_buf(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_hvp_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 0]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 1]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 2]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 0]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 1]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 2]);
    }}

    std::vector<std::int64_t> edge_i;
    std::vector<std::int64_t> edge_j;
    std::vector<{edge_mask_cty}> edge_mask;
    std::vector<std::int64_t> angle_n;
    std::vector<std::int64_t> angle_eij;
    std::vector<std::int64_t> angle_eik;
    std::vector<{angle_mask_cty}> angle_mask;
    edge_i.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    edge_j.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    edge_mask.reserve(static_cast<std::size_t>(n_atoms) * 16u);
    angle_n.reserve(static_cast<std::size_t>(n_atoms) * 64u);
    angle_eij.reserve(static_cast<std::size_t>(n_atoms) * 64u);
    angle_eik.reserve(static_cast<std::size_t>(n_atoms) * 64u);
    angle_mask.reserve(static_cast<std::size_t>(n_atoms) * 64u);

    std::vector<std::pair<double, int>> row_nbors;
    row_nbors.reserve(static_cast<std::size_t>(n_atoms));
    std::vector<std::int64_t> angle_edges;
    angle_edges.reserve(static_cast<std::size_t>(gqc_mlip_hvp_bridge::kASel));

    for (int i = 0; i < n_atoms; ++i) {{
        row_nbors.clear();
        angle_edges.clear();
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
        for (int k = 0; k < keep; ++k) {{
            const std::int64_t eidx = static_cast<std::int64_t>(edge_i.size());
            edge_i.push_back(static_cast<std::int64_t>(i));
            edge_j.push_back(static_cast<std::int64_t>(row_nbors[static_cast<std::size_t>(k)].second));
            edge_mask.push_back({edge_mask_one});
            if (k < gqc_mlip_hvp_bridge::kASel && row_nbors[static_cast<std::size_t>(k)].first < gqc_mlip_hvp_bridge::kARcut2) {{
                angle_edges.push_back(eidx);
            }}
        }}
        const std::size_t na = angle_edges.size();
        for (std::size_t p = 0; p < na; ++p) {{
            for (std::size_t q = 0; q < na; ++q) {{
                angle_n.push_back(static_cast<std::int64_t>(i));
                angle_eij.push_back(angle_edges[p]);
                angle_eik.push_back(angle_edges[q]);
                angle_mask.push_back({angle_mask_one});
            }}
        }}
    }}
    if (edge_i.empty()) {{
        edge_i.push_back(0);
        edge_j.push_back(0);
        edge_mask.push_back({edge_mask_zero});
    }}
    if (angle_n.empty()) {{
        angle_n.push_back(0);
        angle_eij.push_back(0);
        angle_eik.push_back(0);
        angle_mask.push_back({angle_mask_zero});
    }}

    const std::int32_t syms[3] = {{
        static_cast<std::int32_t>(n_atoms),
        static_cast<std::int32_t>(edge_i.size()),
        static_cast<std::int32_t>(angle_n.size())
    }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 3u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_buf.data(), coords_buf.size() * sizeof({coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_d_coords}u), tangent_buf.data(), tangent_buf.size() * sizeof({d_coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_edge_i}u), edge_i.data(), edge_i.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_edge_j}u), edge_j.data(), edge_j.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_edge_mask}u), edge_mask.data(), edge_mask.size() * sizeof({edge_mask_cty}));
    if ({slot_angle_n} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_n})), angle_n.data(), angle_n.size() * sizeof(std::int64_t));
    }}
    if ({slot_angle_eij} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_eij})), angle_eij.data(), angle_eij.size() * sizeof(std::int64_t));
    }}
    if ({slot_angle_eik} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_eik})), angle_eik.data(), angle_eik.size() * sizeof(std::int64_t));
    }}
    if ({slot_angle_mask} >= 0) {{
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_angle_mask})), angle_mask.data(), angle_mask.size() * sizeof({angle_mask_cty}));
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
    if ({slot_fparam} >= 0) {{
        const {fparam_cty} fp[2] = {{ static_cast<{fparam_cty}>(charge), static_cast<{fparam_cty}>(multiplicity) }};
        std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_fparam})), fp, sizeof(fp));
    }}

    const int run_rc = {prefix}model_run(ctx);
    if (run_rc != 0) return run_rc;
    {read_hvp_loop}
    return 0;
}}

}}  // extern "C"
"""

    if loaded.architecture == "dpa3":
        slot_nlist = int(dyn_in["nlist"]["slot"])
        slot_nlist_mask = int(dyn_in["nlist_mask"]["slot"])
        nlist_mask_cty, nlist_mask_one, nlist_mask_zero = _c_mask_type_and_vals(
            str(dyn_in["nlist_mask"]["dtype"]), "nlist_mask"
        )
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
    std::vector<{coords_cty}> coords_buf(static_cast<std::size_t>(n_atoms) * 3u);
    std::vector<{d_coords_cty}> tangent_buf(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_hvp_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 0]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 1]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 2]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 0]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 1]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 2]);
    }}

    const std::size_t total_slots = static_cast<std::size_t>(n_atoms) * static_cast<std::size_t>(gqc_mlip_hvp_bridge::kESel);
    std::vector<std::int64_t> nlist(total_slots, 0);
    std::vector<{nlist_mask_cty}> nlist_mask(total_slots, {nlist_mask_zero});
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
            nlist_mask[base + static_cast<std::size_t>(k)] = {nlist_mask_one};
        }}
    }}

    const std::int32_t syms[1] = {{ static_cast<std::int32_t>(n_atoms) }};
    const int prep_rc = {prefix}model_prepare(ctx, syms, 1u);
    if (prep_rc != 0) return prep_rc;

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_buf.data(), coords_buf.size() * sizeof({coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_d_coords}u), tangent_buf.data(), tangent_buf.size() * sizeof({d_coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist}u), nlist.data(), nlist.size() * sizeof(std::int64_t));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_nlist_mask}u), nlist_mask.data(), nlist_mask.size() * sizeof({nlist_mask_cty}));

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
        const {fparam_cty} fp[2] = {{ static_cast<{fparam_cty}>(charge), static_cast<{fparam_cty}>(multiplicity) }};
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
    slot_dst_type_e = (
        int(dyn_in["dst_type_e"]["slot"]) if "dst_type_e" in dyn_in else -1
    )
    slot_src_type_e = (
        int(dyn_in["src_type_e"]["slot"]) if "src_type_e" in dyn_in else -1
    )
    slot_mask = int(dyn_in["edge_mask"]["slot"]) if "edge_mask" in dyn_in else -1
    edge_mask_cty, edge_mask_one, _ = (
        _c_mask_type_and_vals(str(dyn_in["edge_mask"]["dtype"]), "edge_mask")
        if "edge_mask" in dyn_in
        else ("std::uint8_t", "1u", "0u")
    )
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
    std::vector<{coords_cty}> coords_buf(static_cast<std::size_t>(n_atoms) * 3u);
    std::vector<{d_coords_cty}> tangent_buf(static_cast<std::size_t>(n_atoms) * 3u);
    for (int i = 0; i < n_atoms; ++i) {{
        const int z = atomic_numbers[i];
        if (z <= 0 || z >= {len(z_to_type)}) return -10;
        const int tid = gqc_mlip_hvp_bridge::kZToType[z];
        if (tid < 0) return -10;
        atype[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(tid);
        coords_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 0]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 1]);
        coords_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{coords_cty}>(coords_ang[i * 3 + 2]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 0u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 0]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 1u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 1]);
        tangent_buf[static_cast<std::size_t>(i) * 3u + 2u] = static_cast<{d_coords_cty}>(tangent_ang[i * 3 + 2]);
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

    std::memcpy({prefix}model_slot_ptr(ctx, {slot_coords}u), coords_buf.data(), coords_buf.size() * sizeof({coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_d_coords}u), tangent_buf.data(), tangent_buf.size() * sizeof({d_coords_cty}));
    std::memcpy({prefix}model_slot_ptr(ctx, {slot_atype}u), atype.data(), atype.size() * sizeof(std::int64_t));

    if (!src_idx.empty()) {{
        std::memcpy({prefix}model_slot_ptr(ctx, {slot_src}u), src_idx.data(), src_idx.size() * sizeof(std::int64_t));
        std::memcpy({prefix}model_slot_ptr(ctx, {slot_dst}u), dst_idx.data(), dst_idx.size() * sizeof(std::int64_t));
        if ({slot_dst_type_e} >= 0) {{
            std::vector<std::int64_t> dst_type_e(dst_idx.size());
            for (std::size_t e = 0; e < dst_idx.size(); ++e) {{
                dst_type_e[e] = atype[static_cast<std::size_t>(dst_idx[e])];
            }}
            std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_dst_type_e})), dst_type_e.data(), dst_type_e.size() * sizeof(std::int64_t));
        }}
        if ({slot_src_type_e} >= 0) {{
            std::vector<std::int64_t> src_type_e(src_idx.size());
            for (std::size_t e = 0; e < src_idx.size(); ++e) {{
                src_type_e[e] = atype[static_cast<std::size_t>(src_idx[e])];
            }}
            std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_src_type_e})), src_type_e.data(), src_type_e.size() * sizeof(std::int64_t));
        }}
        if ({slot_mask} >= 0) {{
            std::vector<{edge_mask_cty}> edge_mask_buf(src_idx.size(), {edge_mask_one});
            std::memcpy({prefix}model_slot_ptr(ctx, static_cast<std::size_t>({slot_mask})), edge_mask_buf.data(), edge_mask_buf.size() * sizeof({edge_mask_cty}));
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


def compile_mlip_wasm_bundle(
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
    # Keep WASM-MT at 2 GiB (cross-browser SharedArrayBuffer safety, including Safari)
    # while allowing WASM-ST to grow up to 4 GiB wasm32 linear memory so very large
    # molecules (200-400+ atoms) fall back seamlessly from WebGPU / WASM-MT to WASM-ST.
    max_mem = 2147483648 if threaded else 4294967296
    link_flags: list[str] = [
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sALLOW_MEMORY_GROWTH=1",
        f"-sINITIAL_MEMORY={initial_mem}",
        f"-sMAXIMUM_MEMORY={max_mem}",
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
    loaded: MlipModelSpec,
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
) -> MlipWasmArtifact:
    """Export a coordinate-traced Array-API MLIP (``coords``/``atype`` -> ``energy``/``forces``) to dynamic C++17, WASM (ST/MT), and WebGPU WGSL.

    Edge-graph traces produced by :func:`generativeqc.mlip.spec.trace_edge_mlip`
    (``edge_vec`` -> ``energy``/``edge_grad``) target the CUDA bridge
    (:func:`generativeqc.mlip.cuda_export.compile_mlip_cuda_bundle`) and are
    explicitly rejected here.
    """
    input_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    output_names = set(traced.program.outputs)
    if (
        "coords" not in input_names
        or "atype" not in input_names
        or "forces" not in output_names
    ):
        raise ValueError(
            "export_traced_mlip_bundle requires a coordinate-based trace with inputs "
            "'coords' and 'atype' and output 'forces' (use compile_mlip_cuda_bundle "
            "for edge_vec/edge_grad traces from trace_edge_mlip)"
        )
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
        wasm_path, js_glue_path = compile_mlip_wasm_bundle(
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
        wasm_mt_path, js_mt_glue_path = compile_mlip_wasm_bundle(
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
            hvp_wasm_path, hvp_js_glue_path = compile_mlip_wasm_bundle(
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
            hvp_wasm_mt_path, hvp_js_mt_glue_path = compile_mlip_wasm_bundle(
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
        is_sparse_nea = "edge_i" in traced.dynamic_axes
        manifest["neighbor_layout"] = (
            "dpa3_sparse_nea" if is_sparse_nea else "dpa3_nlist"
        )
        manifest["checkpointed"] = bool("_w_chk_zero" in traced.weight_feeds)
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

    return MlipWasmArtifact(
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


compile_dpa4_wasm_bundle = compile_mlip_wasm_bundle
