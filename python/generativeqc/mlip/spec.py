"""Model-agnostic MLIP specification, functional Array-API tracer, and frontend registry.

This module decouples GenerativeQC's AOT MLIP compilers (CUDA, CPU/WASM, WebGPU)
from any specific MLIP framework or architecture (such as DeePMD DPA4/DPA3).
Any MLIP expressed via standard Python Array API operations — whether loaded
through a pluggable frontend or written directly as a Python function — traces
to the same dynamic ``(N, E)`` TensorIR IR and compiles through the unified
TensorIR compiler shared with DFT.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import typing
from dataclasses import dataclass, field
from pathlib import Path

from .array_api_trace import (
    ArrayApiTracer,
    TracedMlipProgram,
    build_edge_energy_and_grad_program,
)

if typing.TYPE_CHECKING:
    from generativeqc_compiler.array_api.array import SymbolicArray


@dataclass(frozen=True)
class MlipModelSpec:
    """Model-agnostic metadata required by CUDA, CPU/WASM, and WebGPU MLIP bridges."""

    architecture: str
    type_map: tuple[str, ...]
    rcut: float
    charge_offset: int = 0
    max_charge_bin: int = 0
    max_spin_bin: int = 0
    e_sel: int = 0
    a_rcut: float = 0.0
    a_sel: int = 0
    numb_fparam: int = 0
    training_level: str = ""
    extra_metadata: dict[str, typing.Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EdgeGraphInputs:
    """Symbolic dynamic ``(N, E)`` edge-graph inputs passed to ``trace_edge_mlip`` callbacks.

    All fields are standard :class:`~generativeqc_compiler.array_api.array.SymbolicArray`
    objects compatible with Python Array API operations (``xp = graph.xp`` or
    ``array_api_compat.array_namespace(graph.edge_vec)``):

    - ``edge_vec``: ``(E, 3)`` displacement vectors ``r_j - r_i`` in Angstrom (differentiable).
    - ``dst_idx``: ``(E,)`` ``int64`` destination atom indices ``i`` in ``[0, N)``.
    - ``src_idx``: ``(E,)`` ``int64`` source atom indices ``j`` in ``[0, N)`` (optional).
    - ``dst_type``: ``(N,)`` ``int64`` per-atom species indices in ``[0, P)``.
    - ``dst_type_e``: ``(E,)`` ``int64`` destination species indices per edge.
    - ``src_type_e``: ``(E,)`` ``int64`` source species indices per edge.
    """

    edge_vec: SymbolicArray
    dst_idx: SymbolicArray
    dst_type: SymbolicArray
    dst_type_e: SymbolicArray
    src_type_e: SymbolicArray
    tracer: ArrayApiTracer
    n_atoms: int
    n_edges: int
    src_idx: SymbolicArray | None = None
    pair_q: SymbolicArray | None = None
    pair_k: SymbolicArray | None = None
    pair_dst: SymbolicArray | None = None
    n_pairs: int = 0

    @property
    def xp(self) -> ArrayApiTracer:
        """Array-API namespace for symbolic graph construction."""
        return self.tracer


def trace_edge_mlip(
    energy_fn: typing.Callable[
        [EdgeGraphInputs], SymbolicArray | tuple[SymbolicArray, SymbolicArray | None]
    ],
    *,
    rcut: float,
    species: typing.Sequence[str],
    architecture: str = "custom-mlip",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    edge_dtype: str = "float32",
    include_src_idx: bool = False,
    include_edge_pairs: bool = False,
    trace_n_pairs: int = 37,
    weight_min_elements: int = 1,
    training_level: str = "",
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace any pure Array-API edge-graph MLIP function into a dynamic ``(N, E)`` TensorIR program.

    Parameters
    ----------
    energy_fn
        Callable accepting :class:`EdgeGraphInputs` and returning either a
        scalar ``total_energy`` symbolic array or ``(total_energy, atom_energy)``.
        Uses only standard Array API ops plus ``graph.tracer.scatter_add`` /
        ``graph.tracer.indexed_select`` / ``graph.tracer.cubic_spline_1d``.
    rcut
        Interaction cutoff radius in Angstrom.
    species
        Ordered species symbol table (e.g. ``("O", "H")`` or ``("Ar",)``).
    architecture
        Human-readable architecture tag recorded in the compiled manifest and C ABI info.
    trace_n_atoms, trace_n_edges
        Concrete trace extents promoted to symbolic axes ``N`` and ``E``.
    edge_dtype
        Floating-point dtype for ``edge_vec`` (``"float32"`` or ``"float64"``).
    include_src_idx
        When True, also register a symbolic ``src_idx`` ``(E,)`` input.
    weight_min_elements
        Minimum static array size externalized into ``weights.bin``.
    training_level
        Optional metadata string describing the reference level of theory.

    Returns
    -------
    tuple[TracedMlipProgram, MlipModelSpec]
        Traced energy + conservative ``edge_grad`` program and its model specification,
        ready for :func:`generativeqc.mlip.cuda_export.compile_mlip_cuda_bundle`.
    """
    species_tuple = tuple(species)
    if not species_tuple:
        raise ValueError("species must contain at least one element symbol")
    if float(rcut) <= 0.0:
        raise ValueError("rcut must be strictly positive")

    tracer = ArrayApiTracer(weight_min_elements=weight_min_elements)
    n_tr = int(trace_n_atoms)
    e_tr = int(trace_n_edges)
    edge_vec = tracer.register_input(
        "edge_vec", (e_tr, 3), dtype=edge_dtype, differentiable=True
    )
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    src_idx = (
        tracer.register_input("src_idx", (e_tr,), dtype="int64")
        if include_src_idx
        else None
    )
    dst_type = tracer.register_input("dst_type", (n_tr,), dtype="int64")
    dst_type_e = tracer.register_input("dst_type_e", (e_tr,), dtype="int64")
    src_type_e = tracer.register_input("src_type_e", (e_tr,), dtype="int64")
    p_tr = int(trace_n_pairs) if include_edge_pairs else 0
    pair_q = (
        tracer.register_input("pair_q", (p_tr,), dtype="int64")
        if include_edge_pairs
        else None
    )
    pair_k = (
        tracer.register_input("pair_k", (p_tr,), dtype="int64")
        if include_edge_pairs
        else None
    )
    pair_dst = (
        tracer.register_input("pair_dst", (p_tr,), dtype="int64")
        if include_edge_pairs
        else None
    )
    tracer.register_gather_alias(dst_type, dst_idx, dst_type_e)
    if src_idx is not None:
        tracer.register_gather_alias(dst_type, src_idx, src_type_e)

    graph = EdgeGraphInputs(
        edge_vec=edge_vec,
        dst_idx=dst_idx,
        src_idx=src_idx,
        dst_type=dst_type,
        dst_type_e=dst_type_e,
        src_type_e=src_type_e,
        tracer=tracer,
        n_atoms=n_tr,
        n_edges=e_tr,
        pair_q=pair_q,
        pair_k=pair_k,
        pair_dst=pair_dst,
        n_pairs=p_tr,
    )
    with tracer.activate():
        out = energy_fn(graph)

    if isinstance(out, tuple):
        if len(out) != 2:
            raise ValueError(
                "energy_fn must return total_energy or (total_energy, atom_energy)"
            )
        total_energy, atom_energy = out
    else:
        total_energy, atom_energy = out, None

    dyn_axes: dict[str, dict[int, str]] = {
        "edge_vec": {0: "E"},
        "dst_idx": {0: "E"},
        "dst_type": {0: "N"},
        "dst_type_e": {0: "E"},
        "src_type_e": {0: "E"},
    }
    index_targets: dict[str, str] = {"dst_idx": "N"}
    if include_src_idx:
        dyn_axes["src_idx"] = {0: "E"}
        index_targets["src_idx"] = "N"
    sym_order: tuple[str, ...] = ("N", "E")
    if include_edge_pairs:
        dyn_axes["pair_q"] = {0: "P"}
        dyn_axes["pair_k"] = {0: "P"}
        dyn_axes["pair_dst"] = {0: "P"}
        index_targets["pair_q"] = "E"
        index_targets["pair_k"] = "E"
        index_targets["pair_dst"] = "N"
        sym_order = ("N", "E", "P")

    traced = build_edge_energy_and_grad_program(
        total_energy,
        atom_energy_node=atom_energy,
        edge_vec_name="edge_vec",
        weight_feeds=tracer.weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=index_targets,
    )
    spec = MlipModelSpec(
        architecture=str(architecture),
        type_map=species_tuple,
        rcut=float(rcut),
        training_level=str(training_level),
    )
    return traced, spec


MlipFrontendLoader = typing.Callable[..., tuple[TracedMlipProgram, MlipModelSpec]]

_MLIP_FRONTENDS: dict[str, MlipFrontendLoader] = {}
_BUILTINS_REGISTERED = False


def register_mlip_frontend(name: str, loader: MlipFrontendLoader) -> None:
    """Register a pluggable MLIP frontend loader under ``name``."""
    key = name.strip().lower()
    if not key:
        raise ValueError("frontend name must be non-empty")
    _MLIP_FRONTENDS[key] = loader


def _ensure_builtin_frontends() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    _BUILTINS_REGISTERED = True
    # Only the native Array-API DeePMD dpmodel bridge ships inside generativeqc;
    # third-party MLIP frontends register via Python entry points or `python:mod:fn`.
    try:
        importlib.import_module(".frontends.deepmd", __package__)
    except ImportError:
        pass
    for ep in importlib.metadata.entry_points(group="generativeqc.mlip.frontends"):
        key = ep.name.strip().lower()
        if key and key not in _MLIP_FRONTENDS:
            try:
                _MLIP_FRONTENDS[key] = ep.load()
            except (ImportError, AttributeError):
                continue


def list_mlip_frontends() -> tuple[str, ...]:
    """Return all registered MLIP frontend names."""
    _ensure_builtin_frontends()
    return tuple(sorted(_MLIP_FRONTENDS))


def _load_python_callable_mlip(
    spec_str: str, **kwargs: typing.Any
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Resolve ``python:module.path:callable`` returning ``(TracedMlipProgram, MlipModelSpec)``."""
    body = spec_str.removeprefix("python:")
    if ":" not in body:
        raise ValueError(
            f"python frontend source must have form 'python:module.path:fn', got {spec_str!r}"
        )
    mod_name, attr_name = body.rsplit(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name)
    result = fn(**kwargs)
    if (
        not isinstance(result, tuple)
        or len(result) != 2
        or not isinstance(result[0], TracedMlipProgram)
        or not isinstance(result[1], MlipModelSpec)
    ):
        raise TypeError(f"{spec_str!r} must return (TracedMlipProgram, MlipModelSpec)")
    return result


def load_and_trace_mlip(
    source: str | Path,
    *,
    frontend: str = "auto",
    **kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load and trace an MLIP from any registered frontend or ``python:mod:fn`` spec."""
    src_str = str(source)
    key = frontend.strip().lower()
    if key == "python" or (key == "auto" and src_str.startswith("python:")):
        return _load_python_callable_mlip(src_str, **kwargs)

    _ensure_builtin_frontends()
    if key == "auto":
        p = Path(source)
        if p.is_dir() or p.suffix in (".dp", ".json", ".jax"):
            key = "dpa3"
        else:
            key = "dpa4c"

    loader = _MLIP_FRONTENDS.get(key)
    if loader is None:
        avail = ", ".join(sorted(_MLIP_FRONTENDS)) or "(none)"
        raise ValueError(
            f"unknown MLIP frontend {frontend!r}; registered frontends: {avail} (or 'python:mod:fn')"
        )
    return loader(source, **kwargs)
