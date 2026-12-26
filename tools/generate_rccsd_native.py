"""Generate runtime-shape native RCCSD evaluators from the audited TensorIR.

The emitted CPU and CUDA programs are a productization bridge for #149 C.  They
consume the same #148 physical residual DAGs as the Python validation path via
the shared dynamic-shape TensorIR backend in ``generativeqc_compiler.tensor``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import multiprocessing
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "python"))

from generativeqc_compiler.cc.doubles import build_ccsd_program
from generativeqc_compiler.cc.gradient_equations import (
    build_fock_small_weight_program,
    build_fock_weight_program,
    build_hamiltonian_eri_weight_program,
    build_hamiltonian_programs,
    build_hamiltonian_small_weight_program,
)
from generativeqc_compiler.cc.lambda_equations import (
    PARAMETERS,
    build_lambda_programs,
    build_parameter_vjp,
)
from generativeqc_compiler.cc.native_support import (
    INPUT_NAMES,
    iteration_program,
    iteration_reuse_plan,
    restricted_pairs_cpp,
)
from generativeqc_compiler.cc.triples_fock_response import (
    build_runtime_triples_resolvent_program,
    build_triples_fock_moment_program,
)
from generativeqc_compiler.cc.triples_tiles import build_runtime_tile_triples_program
from generativeqc_compiler.method.cc_denominators import canonical_denominators_cpp
from generativeqc_compiler.tensor import native_dynamic_cpu as _native_dynamic_cpu
from generativeqc_compiler.tensor.ad_program import transpose_program
from generativeqc_compiler.tensor.native_dynamic import (
    REPRESENTATIVE,
    TRIPLES_RESPONSE_INPUTS,
    CudaKernelPool,
    add_cross_size_arena_argument,
    arena_plan,
    cpu_linalg_include_guard,
    cross_size_arena_candidate,
    cross_size_arena_selected,
    emit_cpu_function,
    emit_cuda_program,
    emit_independent_admission,
    emit_independent_cpu,
    emit_independent_cuda,
    emit_required_function,
    execution_nodes,
    packed_batched_matrix_gemm,
    packed_matrix_gemm,
    prepare_production,
    reassociated_independent,
    scaled_bilinear_cpp,
)
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.scaled_arithmetic import emit_scaled_bilinear

_ORIGINAL_EMIT_CPU_FUNCTION = emit_cpu_function
_ORIGINAL_EMIT_INDEPENDENT_CPU = emit_independent_cpu

_RESPONSE_SEED_SIGNATURE = (
    "const Inputs& inputs,const double* bar_correlation_energy,"
    "const double* bar_singles_residual,const double* bar_doubles_residual"
)
_RESPONSE_SEED_OVERRIDES = {
    "bar_correlation_energy": "bar_correlation_energy",
    "bar_singles_residual": "bar_singles_residual",
    "bar_doubles_residual": "bar_doubles_residual",
}


def _resolve_worker_count(task_count: int) -> int:
    """Resolve deterministic worker parallelism from GENERATIVEQC_CODEGEN_JOBS."""
    if task_count <= 1:
        return 1
    raw = os.environ.get("GENERATIVEQC_CODEGEN_JOBS", "").strip()
    if raw:
        try:
            requested = int(raw)
        except ValueError:
            requested = 0
    else:
        requested = 0
    if requested <= 0:
        requested = min(os.cpu_count() or 1, 8)
    return max(1, min(requested, task_count))


def _emit_cpu_section(group: str) -> dict[str, object]:
    """Build, prepare, and render one independent RCCSD CPU header section."""
    if group == "iteration":
        iteration = prepare_production(iteration_program(*REPRESENTATIVE), "cpu")
        iteration_reuse = iteration_reuse_plan(iteration)
        iteration_cuda = prepare_production(iteration_program(*REPRESENTATIVE), "cuda")
        cuda_reuse = iteration_reuse_plan(iteration_cuda)
        if iteration_reuse.identity != cuda_reuse.identity or arena_plan(
            iteration, retained_nodes=iteration_reuse.invariant_nodes
        ) != arena_plan(iteration_cuda, retained_nodes=cuda_reuse.invariant_nodes):
            raise ValueError("iteration CPU/CUDA reuse proof or pinned arena diverged")
        iteration_bindings = [
            recipe
            for node in iteration_cuda.live_nodes
            if (
                recipe := (packed_matrix_gemm(node) or packed_batched_matrix_gemm(node))
            )
            is not None
        ]
        iteration_dimensions = sorted(
            {dimension for recipe in iteration_bindings for dimension in recipe[2:]}
        )
        return {
            "equation_hash": iteration.provenance["physical_equation"],
            "prepared_contractions": len(iteration_bindings),
            "dimensions": iteration_dimensions,
            "program_hash": iteration.logical_hash,
            "reuse_plan_hash": iteration_reuse.identity,
            "invariant_op_count": len(iteration_reuse.invariant_nodes),
            "dynamic_op_count": len(iteration_reuse.dynamic_nodes),
            "required": [
                emit_required_function(iteration, "iteration_arena_elements"),
                emit_required_function(
                    iteration,
                    "iteration_reuse_arena_elements",
                    retained_nodes=iteration_reuse.invariant_nodes,
                ),
            ],
            "cpu": [
                emit_cpu_function(iteration, "run_iteration_cpu", "IterationOutputs"),
                emit_cpu_function(
                    iteration,
                    "run_iteration_reuse_prepare_cpu",
                    "void",
                    reuse_plan=iteration_reuse,
                    reuse_phase="prepare",
                ),
                emit_cpu_function(
                    iteration,
                    "run_iteration_reused_cpu",
                    "IterationOutputs",
                    reuse_plan=iteration_reuse,
                    reuse_phase="dynamic",
                ),
            ],
        }
    if group == "replay":
        expanded = build_ccsd_program(
            *REPRESENTATIVE, form="expanded", diagnostics=False
        )
        replay = prepare_production(expanded, "cpu", preserve_reduction_order=True)
        replay_fast = reassociated_independent(expanded, "cpu")
        return {
            "hash": replay.logical_hash,
            "required": [emit_independent_admission(replay, replay_fast, "replay")],
            "cpu": [
                emit_independent_cpu(replay, replay_fast, "replay", "ReplayOutputs")
            ],
        }
    if group == "lambda_shared":
        lambda_programs = build_lambda_programs(*REPRESENTATIVE, form="shared")
        lambda_rhs = prepare_production(lambda_programs.energy_vjp.program, "cpu")
        lambda_transpose = prepare_production(
            lambda_programs.residual_vjp.program, "cpu"
        )
        return {
            "rhs_hash": lambda_rhs.logical_hash,
            "transpose_hash": lambda_transpose.logical_hash,
            "required": [
                emit_required_function(lambda_rhs, "lambda_rhs_arena_elements"),
                emit_required_function(
                    lambda_transpose, "lambda_transpose_arena_elements"
                ),
            ],
            "cpu": [
                emit_cpu_function(
                    lambda_rhs,
                    "run_lambda_rhs_cpu",
                    "LambdaOutputs",
                    signature="const Inputs& inputs,const double* bar_correlation_energy",
                    input_overrides={
                        "bar_correlation_energy": "bar_correlation_energy"
                    },
                ),
                emit_cpu_function(
                    lambda_transpose,
                    "run_lambda_transpose_cpu",
                    "LambdaOutputs",
                    signature=(
                        "const Inputs& inputs,const double* bar_singles_residual,"
                        "const double* bar_doubles_residual"
                    ),
                    input_overrides={
                        "bar_singles_residual": "bar_singles_residual",
                        "bar_doubles_residual": "bar_doubles_residual",
                    },
                ),
            ],
        }
    if group == "lambda_expanded":
        lambda_independent = build_lambda_programs(*REPRESENTATIVE, form="expanded")
        independent_rhs = prepare_production(
            lambda_independent.energy_vjp.program,
            "cpu",
            preserve_reduction_order=True,
        )
        independent_transpose = prepare_production(
            lambda_independent.residual_vjp.program,
            "cpu",
            preserve_reduction_order=True,
        )
        independent_rhs_fast = reassociated_independent(
            lambda_independent.energy_vjp.program, "cpu"
        )
        independent_transpose_fast = reassociated_independent(
            lambda_independent.residual_vjp.program, "cpu"
        )
        return {
            "rhs_hash": independent_rhs.logical_hash,
            "transpose_hash": independent_transpose.logical_hash,
            "required": [
                emit_independent_admission(
                    independent_rhs, independent_rhs_fast, "lambda_independent_rhs"
                ),
                emit_independent_admission(
                    independent_transpose,
                    independent_transpose_fast,
                    "lambda_independent_transpose",
                ),
            ],
            "cpu": [
                emit_independent_cpu(
                    independent_rhs,
                    independent_rhs_fast,
                    "lambda_independent_rhs",
                    "LambdaOutputs",
                    seeds=("bar_correlation_energy",),
                ),
                emit_independent_cpu(
                    independent_transpose,
                    independent_transpose_fast,
                    "lambda_independent_transpose",
                    "LambdaOutputs",
                    seeds=("bar_singles_residual", "bar_doubles_residual"),
                ),
            ],
        }
    if group in ("parameter_vjps_0", "parameter_vjps_1"):
        mid = len(PARAMETERS) // 2
        selected = PARAMETERS[:mid] if group == "parameter_vjps_0" else PARAMETERS[mid:]
        lambda_programs = build_lambda_programs(*REPRESENTATIVE, form="shared")
        hashes: list[str] = []
        required: list[str] = []
        cpu: list[str] = []
        for parameter in selected:
            program = prepare_production(
                build_parameter_vjp(lambda_programs.primal, parameter).program,
                "cpu",
            )
            hashes.append(
                f'inline constexpr const char* parameter_{parameter}_program_hash="{program.logical_hash}";'
            )
            required.append(
                emit_required_function(program, f"parameter_{parameter}_arena_elements")
            )
            cpu.append(
                emit_cpu_function(
                    program,
                    f"run_parameter_{parameter}_cpu",
                    "ParameterOutput",
                    signature=_RESPONSE_SEED_SIGNATURE,
                    input_overrides=_RESPONSE_SEED_OVERRIDES,
                )
            )
        return {"hashes": hashes, "required": required, "cpu": cpu}
    if group == "hamiltonian_core":
        hamiltonian = build_hamiltonian_programs(
            *REPRESENTATIVE, explicit_density_input=True
        )
        hamiltonian_control = prepare_production(
            Program(
                {
                    name: hamiltonian.weights.outputs[name]
                    for name in ("stationarity", "orbital_rhs")
                },
                provenance={
                    "parent": hamiltonian.weights.logical_hash,
                    "scope": "orbital-control response without retained ERI cotangent",
                },
            ),
            "cpu",
        )
        hamiltonian_weights = prepare_production(hamiltonian.weights, "cpu")
        orbital_jvp = prepare_production(hamiltonian.orbital_jvp.program, "cpu")
        hamiltonian_input_names = tuple(
            sorted(
                n.attrs["name"]
                for n in hamiltonian_weights.live_nodes
                if n.op == "input"
            )
        )
        hamiltonian_control_input_names = tuple(
            sorted(
                n.attrs["name"]
                for n in hamiltonian_control.live_nodes
                if n.op == "input"
            )
        )
        orbital_jvp_input_names = tuple(
            sorted(n.attrs["name"] for n in orbital_jvp.live_nodes if n.op == "input")
        )
        return {
            "hamiltonian_input_names": hamiltonian_input_names,
            "orbital_jvp_input_names": orbital_jvp_input_names,
            "weights_hash": hamiltonian_weights.logical_hash,
            "control_hash": hamiltonian_control.logical_hash,
            "orbital_jvp_hash": orbital_jvp.logical_hash,
            "weights_required": emit_required_function(
                hamiltonian_weights, "hamiltonian_weights_arena_elements"
            ),
            "control_required": emit_required_function(
                hamiltonian_control, "hamiltonian_control_arena_elements"
            ),
            "orbital_jvp_required": emit_required_function(
                orbital_jvp, "orbital_jvp_arena_elements"
            ),
            "weights_cpu": emit_cpu_function(
                hamiltonian_weights,
                "run_hamiltonian_weights_cpu",
                "HamiltonianOutputs",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in hamiltonian_input_names
                },
            ),
            "control_cpu": emit_cpu_function(
                hamiltonian_control,
                "run_hamiltonian_control_cpu",
                "HamiltonianControlOutputs",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in hamiltonian_control_input_names
                },
            ),
            "orbital_jvp_cpu": emit_cpu_function(
                orbital_jvp,
                "run_orbital_jvp_cpu",
                "OrbitalJvpOutput",
                signature="const OrbitalJvpInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in orbital_jvp_input_names
                },
            ),
        }
    if group == "hamiltonian_aux":
        hamiltonian_small_weights = prepare_production(
            build_hamiltonian_small_weight_program(
                *REPRESENTATIVE, explicit_density_input=True
            ),
            "cpu",
        )
        hamiltonian_eri_weights = prepare_production(
            build_hamiltonian_eri_weight_program(
                *REPRESENTATIVE, explicit_density_input=True
            ),
            "cpu",
        )
        small_inputs = tuple(
            sorted(
                n.attrs["name"]
                for n in hamiltonian_small_weights.live_nodes
                if n.op == "input"
            )
        )
        eri_inputs = tuple(
            sorted(
                n.attrs["name"]
                for n in hamiltonian_eri_weights.live_nodes
                if n.op == "input"
            )
        )
        return {
            "small_hash": hamiltonian_small_weights.logical_hash,
            "eri_hash": hamiltonian_eri_weights.logical_hash,
            "small_required": emit_required_function(
                hamiltonian_small_weights, "hamiltonian_small_weights_arena_elements"
            ),
            "eri_required": emit_required_function(
                hamiltonian_eri_weights, "hamiltonian_eri_weights_arena_elements"
            ),
            "small_cpu": emit_cpu_function(
                hamiltonian_small_weights,
                "run_hamiltonian_small_weights_cpu",
                "HamiltonianSmallOutputs",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={name: f"inputs.{name}" for name in small_inputs},
            ),
            "eri_cpu": emit_cpu_function(
                hamiltonian_eri_weights,
                "run_hamiltonian_eri_weights_cpu",
                "EriWeightOutput",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={name: f"inputs.{name}" for name in eri_inputs},
            ),
        }
    if group == "fock_weights":
        fock_weights = prepare_production(
            build_fock_weight_program(*REPRESENTATIVE, explicit_density_input=True),
            "cpu",
        )
        fock_small_weights = prepare_production(
            build_fock_small_weight_program(
                *REPRESENTATIVE, explicit_density_input=True
            ),
            "cpu",
        )
        fock_weight_input_names = tuple(
            sorted(n.attrs["name"] for n in fock_weights.live_nodes if n.op == "input")
        )
        return {
            "fock_weight_input_names": fock_weight_input_names,
            "fock_hash": fock_weights.logical_hash,
            "fock_small_hash": fock_small_weights.logical_hash,
            "fock_required": emit_required_function(
                fock_weights, "fock_weights_arena_elements"
            ),
            "fock_small_required": emit_required_function(
                fock_small_weights, "fock_small_weights_arena_elements"
            ),
            "fock_cpu": emit_cpu_function(
                fock_weights,
                "run_fock_weights_cpu",
                "HamiltonianOutputs",
                signature="const FockWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in fock_weight_input_names
                },
            ),
            "fock_small_cpu": emit_cpu_function(
                fock_small_weights,
                "run_fock_small_weights_cpu",
                "HamiltonianSmallOutputs",
                signature="const FockWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in fock_weight_input_names
                },
            ),
        }
    if group == "triples":
        triples_primal = build_runtime_tile_triples_program(*REPRESENTATIVE, capacity=6)
        triples_response = prepare_production(
            transpose_program(
                triples_primal,
                ("triples_energy",),
                inputs=TRIPLES_RESPONSE_INPUTS,
                max_elements=100_000_000,
            ).program,
            "cpu",
        )
        triples_input_nodes = {
            n.attrs["name"]: n for n in triples_response.live_nodes if n.op == "input"
        }
        triples_input_names = tuple(sorted(triples_input_nodes))
        return {
            "input_decls": [
                f"  const {'std::int64_t' if triples_input_nodes[name].spec.dtype == 'int64' else 'double'}* {name}{{}};"
                for name in triples_input_names
            ],
            "hash": triples_response.logical_hash,
            "required": emit_required_function(
                triples_response, "triples_response_arena_elements", batch_dim=True
            ),
            "cpu": emit_cpu_function(
                triples_response,
                "run_triples_response_cpu",
                "TriplesResponseOutputs",
                signature="const TriplesResponseInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in triples_input_names
                },
                batch_dim=True,
            ),
        }
    raise ValueError(f"unknown RCCSD CPU codegen group: {group}")


def _cpu_section_worker(task: tuple[str, bool]) -> tuple[str, dict[str, object]]:
    """Worker entrypoint executing one RCCSD CPU section under active arena policy."""
    group, cross_size_arena = task
    with cross_size_arena_candidate(cross_size_arena):
        return group, _emit_cpu_section(group)


def cpu_header() -> str:
    """Share admission metadata with CUDA, but keep host evaluators CPU-only."""
    groups = (
        "iteration",
        "replay",
        "lambda_shared",
        "lambda_expanded",
        "parameter_vjps_0",
        "parameter_vjps_1",
        "hamiltonian_core",
        "hamiltonian_aux",
        "fock_weights",
        "triples",
    )
    # Preserve in-process monkeypatch hooks (e.g. test_rccsd_arena_liveness.py)
    # that intercept emission boundaries inside the caller process.
    emitters_patched = (
        emit_cpu_function is not _ORIGINAL_EMIT_CPU_FUNCTION
        or _native_dynamic_cpu.emit_cpu_function is not _ORIGINAL_EMIT_CPU_FUNCTION
        or emit_independent_cpu is not _ORIGINAL_EMIT_INDEPENDENT_CPU
    )
    workers = 1 if emitters_patched else _resolve_worker_count(len(groups))
    sections: dict[str, dict[str, object]] = {}
    if workers <= 1:
        for group in groups:
            sections[group] = _emit_cpu_section(group)
    else:
        # Run the first group in-process so tools/run_codegen.py records transitive
        # compiler imports in its Ninja depfile before fanning out remaining groups.
        sections[groups[0]] = _emit_cpu_section(groups[0])
        cross_size_arena = cross_size_arena_selected()
        remaining = [(group, cross_size_arena) for group in groups[1:]]
        worker = (
            _cpu_section_worker
            if __name__ == "tools.generate_rccsd_native"
            else importlib.import_module(
                "tools.generate_rccsd_native"
            )._cpu_section_worker
        )

        prior_pythonpath = os.environ.get("PYTHONPATH")
        required_paths = [str(ROOT / "python"), str(ROOT)]
        existing_paths = prior_pythonpath.split(os.pathsep) if prior_pythonpath else []
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [
                *required_paths,
                *[p for p in existing_paths if p and p not in required_paths],
            ]
        )
        try:
            methods = multiprocessing.get_all_start_methods()
            start_method = "forkserver" if "forkserver" in methods else "spawn"
            mp_context = multiprocessing.get_context(start_method)
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(workers, len(remaining)),
                mp_context=mp_context,
            ) as executor:
                for group, payload in executor.map(worker, remaining):
                    sections[group] = payload
        finally:
            if prior_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = prior_pythonpath

    it = sections["iteration"]
    rp = sections["replay"]
    ls = sections["lambda_shared"]
    le = sections["lambda_expanded"]
    pv0 = sections["parameter_vjps_0"]
    pv1 = sections["parameter_vjps_1"]
    hc = sections["hamiltonian_core"]
    ha = sections["hamiltonian_aux"]
    fw = sections["fock_weights"]
    tr = sections["triples"]
    return "\n".join(
        [
            "// Generated by tools/generate_rccsd_native.py from #148 TensorIR.",
            "#pragma once",
            "#include <algorithm>",
            "#include <cmath>",
            "#include <cstddef>",
            "#include <cstdint>",
            cpu_linalg_include_guard(),
            "#include <initializer_list>",
            "#include <limits>",
            "#include <stdexcept>",
            canonical_denominators_cpp(),
            restricted_pairs_cpp(),
            "namespace generativeqc::cc::generated {",
            scaled_bilinear_cpp(),
            'inline std::size_t checked_add(std::size_t a,std::size_t b){if(b>std::numeric_limits<std::size_t>::max()-a)throw std::length_error("RCCSD size overflow");return a+b;}',
            'inline std::size_t checked_product(std::initializer_list<std::size_t> values){std::size_t x=1;for(auto v:values){if(v&&x>std::numeric_limits<std::size_t>::max()/v)throw std::length_error("RCCSD size overflow");x*=v;}return x;}',
            "struct Inputs {",
            *[f"  const double* {name}{{}};" for name in INPUT_NAMES],
            "  const double* canonical_eps{}; double canonical_level_shift{};",
            "};",
            "struct IterationOutputs { double energy{}; const double* r1{}; const double* r2{}; const double* next_t1{}; const double* next_t2{}; };",
            "struct ReplayOutputs { double energy{}; const double* r1{}; const double* r2{}; };",
            "struct LambdaOutputs { const double* t1{}; const double* t2{}; };",
            "struct ParameterOutput { const double* values{}; };",
            "struct HamiltonianWeightInputs {",
            *[
                f"  const double* {name}{{}};"
                for name in hc["hamiltonian_input_names"]  # type: ignore[union-attr]
            ],
            "};",
            "struct OrbitalJvpInputs {",
            *[
                f"  const double* {name}{{}};"
                for name in hc["orbital_jvp_input_names"]  # type: ignore[union-attr]
            ],
            "};",
            "struct FockWeightInputs {",
            *[
                f"  const double* {name}{{}};"
                for name in fw["fock_weight_input_names"]  # type: ignore[union-attr]
            ],
            "};",
            "struct TriplesResponseInputs {",
            *tr["input_decls"],  # type: ignore[misc]
            "};",
            "struct HamiltonianOutputs { const double* hcore{}; const double* eri{}; const double* overlap{}; const double* rotation_gradient{}; const double* stationarity{}; const double* orbital_rhs{}; };",
            "struct HamiltonianControlOutputs { const double* stationarity{}; const double* orbital_rhs{}; };",
            "struct HamiltonianSmallOutputs { const double* hcore{}; const double* overlap{}; const double* rotation_gradient{}; const double* stationarity{}; const double* orbital_rhs{}; };",
            "struct EriWeightOutput { const double* eri{}; };",
            "struct OrbitalJvpOutput { const double* d_fov{}; };",
            "struct TriplesResponseOutputs {",
            *[f"  const double* {name}{{}};" for name in TRIPLES_RESPONSE_INPUTS],
            "};",
            f'inline constexpr const char* iteration_equation_hash="{it["equation_hash"]}";',
            f"inline constexpr std::size_t iteration_prepared_contractions={it['prepared_contractions']};",
            (
                "inline bool iteration_prepared_dimensions_fit(std::size_t o,std::size_t v){"
                "[[maybe_unused]] const auto n=checked_add(o,v);try{return "
                "iteration_prepared_contractions!=0 && "
                + " && ".join(
                    f"{dimension}<=2147483647ULL"
                    for dimension in it["dimensions"]  # type: ignore[union-attr]
                )
                + ";}catch(const std::length_error&){return false;}}"
            ),
            f'inline constexpr const char* iteration_program_hash="{it["program_hash"]}";',
            f'inline constexpr const char* iteration_reuse_plan_hash="{it["reuse_plan_hash"]}";',
            f"inline constexpr std::size_t iteration_invariant_operation_count={it['invariant_op_count']};",
            f"inline constexpr std::size_t iteration_dynamic_operation_count={it['dynamic_op_count']};",
            f'inline constexpr const char* replay_equation_hash="{rp["hash"]}";',
            f'inline constexpr const char* lambda_rhs_program_hash="{ls["rhs_hash"]}";',
            f'inline constexpr const char* lambda_transpose_program_hash="{ls["transpose_hash"]}";',
            f'inline constexpr const char* lambda_independent_rhs_program_hash="{le["rhs_hash"]}";',
            f'inline constexpr const char* lambda_independent_transpose_program_hash="{le["transpose_hash"]}";',
            *pv0["hashes"],  # type: ignore[misc]
            *pv1["hashes"],  # type: ignore[misc]
            f'inline constexpr const char* hamiltonian_weights_program_hash="{hc["weights_hash"]}";',
            f'inline constexpr const char* hamiltonian_control_program_hash="{hc["control_hash"]}";',
            f'inline constexpr const char* hamiltonian_small_weights_program_hash="{ha["small_hash"]}";',
            f'inline constexpr const char* hamiltonian_eri_weights_program_hash="{ha["eri_hash"]}";',
            f'inline constexpr const char* orbital_jvp_program_hash="{hc["orbital_jvp_hash"]}";',
            f'inline constexpr const char* fock_weights_program_hash="{fw["fock_hash"]}";',
            f'inline constexpr const char* fock_small_weights_program_hash="{fw["fock_small_hash"]}";',
            f'inline constexpr const char* triples_response_program_hash="{tr["hash"]}";',
            *it["required"],  # type: ignore[misc]
            *rp["required"],  # type: ignore[misc]
            *ls["required"],  # type: ignore[misc]
            *le["required"],  # type: ignore[misc]
            *pv0["required"],  # type: ignore[misc]
            *pv1["required"],  # type: ignore[misc]
            hc["weights_required"],  # type: ignore[list-item]
            hc["control_required"],  # type: ignore[list-item]
            ha["small_required"],  # type: ignore[list-item]
            ha["eri_required"],  # type: ignore[list-item]
            hc["orbital_jvp_required"],  # type: ignore[list-item]
            fw["fock_required"],  # type: ignore[list-item]
            fw["fock_small_required"],  # type: ignore[list-item]
            tr["required"],  # type: ignore[list-item]
            "#ifndef __CUDACC__",
            *it["cpu"],  # type: ignore[misc]
            *rp["cpu"],  # type: ignore[misc]
            *ls["cpu"],  # type: ignore[misc]
            *le["cpu"],  # type: ignore[misc]
            *pv0["cpu"],  # type: ignore[misc]
            *pv1["cpu"],  # type: ignore[misc]
            hc["weights_cpu"],  # type: ignore[list-item]
            hc["control_cpu"],  # type: ignore[list-item]
            ha["small_cpu"],  # type: ignore[list-item]
            ha["eri_cpu"],  # type: ignore[list-item]
            hc["orbital_jvp_cpu"],  # type: ignore[list-item]
            fw["fock_cpu"],  # type: ignore[list-item]
            fw["fock_small_cpu"],  # type: ignore[list-item]
            tr["cpu"],  # type: ignore[list-item]
            "#endif",
            "}",
            "",
        ]
    )


def cuda_source() -> str:
    """Emit resident CUDA RCCSD/response kernels and launchers."""
    iteration = prepare_production(iteration_program(*REPRESENTATIVE), "cuda")
    iteration_reuse = iteration_reuse_plan(iteration)
    expanded = build_ccsd_program(*REPRESENTATIVE, form="expanded", diagnostics=False)
    replay = prepare_production(expanded, "cuda", preserve_reduction_order=True)
    replay_fast = reassociated_independent(expanded, "cuda")
    lambda_programs = build_lambda_programs(*REPRESENTATIVE, form="shared")
    lambda_independent = build_lambda_programs(*REPRESENTATIVE, form="expanded")
    lambda_rhs = prepare_production(lambda_programs.energy_vjp.program, "cuda")
    lambda_transpose = prepare_production(lambda_programs.residual_vjp.program, "cuda")
    independent_rhs = prepare_production(
        lambda_independent.energy_vjp.program,
        "cuda",
        preserve_reduction_order=True,
    )
    independent_transpose = prepare_production(
        lambda_independent.residual_vjp.program,
        "cuda",
        preserve_reduction_order=True,
    )
    independent_rhs_fast = reassociated_independent(
        lambda_independent.energy_vjp.program, "cuda"
    )
    independent_transpose_fast = reassociated_independent(
        lambda_independent.residual_vjp.program, "cuda"
    )
    parameter_vjps = {
        parameter: prepare_production(
            build_parameter_vjp(lambda_programs.primal, parameter).program,
            "cuda",
        )
        for parameter in PARAMETERS
    }
    hamiltonian = build_hamiltonian_programs(
        *REPRESENTATIVE, explicit_density_input=True
    )
    hamiltonian_weights = prepare_production(hamiltonian.weights, "cuda")
    hamiltonian_small_weights = prepare_production(
        build_hamiltonian_small_weight_program(
            *REPRESENTATIVE, explicit_density_input=True
        ),
        "cuda",
    )
    hamiltonian_eri_weights = prepare_production(
        build_hamiltonian_eri_weight_program(
            *REPRESENTATIVE, explicit_density_input=True
        ),
        "cuda",
    )
    orbital_jvp = prepare_production(hamiltonian.orbital_jvp.program, "cuda")
    fock_weights = prepare_production(
        build_fock_weight_program(*REPRESENTATIVE, explicit_density_input=True),
        "cuda",
    )
    fock_small_weights = prepare_production(
        build_fock_small_weight_program(*REPRESENTATIVE, explicit_density_input=True),
        "cuda",
    )
    hamiltonian_input_names = tuple(
        sorted(
            n.attrs["name"] for n in hamiltonian_weights.live_nodes if n.op == "input"
        )
    )
    orbital_jvp_input_names = tuple(
        sorted(n.attrs["name"] for n in orbital_jvp.live_nodes if n.op == "input")
    )
    fock_weight_input_names = tuple(
        sorted(n.attrs["name"] for n in fock_weights.live_nodes if n.op == "input")
    )
    energy_seed = {"bar_correlation_energy": "s.bar_correlation_energy"}
    residual_seed = {
        "bar_singles_residual": "s.bar_singles_residual",
        "bar_doubles_residual": "s.bar_doubles_residual",
    }
    response_seed_overrides = {
        "bar_correlation_energy": "s.bar_correlation_energy",
        "bar_singles_residual": "s.bar_singles_residual",
        "bar_doubles_residual": "s.bar_doubles_residual",
    }
    kernel_pool = CudaKernelPool("rccsd_response")
    return "\n".join(
        [
            "// Generated by tools/generate_rccsd_native.py from #148 TensorIR.",
            '#include "tensor/cuda_reduction.cuh"',
            '#include "cc/cuda_solver_support.cuh"',
            '#include "generated_rccsd_cpu.hpp"',
            "namespace generativeqc::cc::generated {",
            emit_cuda_program(
                iteration,
                "iteration",
                "DeviceIterationOutputs",
                parallel_scalar_reductions=True,
            ),
            emit_cuda_program(
                iteration,
                "iteration_reuse_prepare",
                "void",
                arena_field="iteration_reuse_arena",
                kernel_prefix="iteration",
                emit_kernels=False,
                reuse_plan=iteration_reuse,
                reuse_phase="prepare",
            ),
            emit_cuda_program(
                iteration,
                "iteration_reused",
                "DeviceIterationOutputs",
                arena_field="iteration_reuse_arena",
                kernel_prefix="iteration",
                emit_kernels=False,
                reuse_plan=iteration_reuse,
                reuse_phase="dynamic",
                # Do not erase a failed asynchronous preparation before its
                # future owner has synchronized and checked the error word.
                reset_error=False,
            ),
            # Reuse the original scalar kernels for non-contraction nodes;
            # only the traversal and immutable typed bindings differ.
            emit_cuda_program(
                iteration,
                "iteration_prepared",
                "DeviceIterationOutputs",
                arena_field="iteration_arena",
                prepared_contractions="(*s.conventional_contractions)",
                kernel_prefix="iteration",
                emit_kernels=False,
            ),
            emit_independent_cuda(
                replay,
                replay_fast,
                "replay",
                "DeviceReplayOutputs",
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                lambda_rhs,
                "lambda_rhs",
                "DeviceLambdaOutputs",
                input_overrides=energy_seed,
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                lambda_transpose,
                "lambda_transpose",
                "DeviceLambdaOutputs",
                input_overrides=residual_seed,
                kernel_pool=kernel_pool,
            ),
            emit_independent_cuda(
                independent_rhs,
                independent_rhs_fast,
                "lambda_independent_rhs",
                "DeviceLambdaOutputs",
                input_overrides=energy_seed,
                kernel_pool=kernel_pool,
            ),
            emit_independent_cuda(
                independent_transpose,
                independent_transpose_fast,
                "lambda_independent_transpose",
                "DeviceLambdaOutputs",
                input_overrides=residual_seed,
                kernel_pool=kernel_pool,
            ),
            *[
                emit_cuda_program(
                    program,
                    f"parameter_{parameter}",
                    "DeviceParameterOutput",
                    input_overrides=response_seed_overrides,
                    kernel_pool=kernel_pool,
                )
                for parameter, program in parameter_vjps.items()
            ],
            emit_cuda_program(
                hamiltonian_weights,
                "hamiltonian_weights",
                "DeviceHamiltonianOutputs",
                input_overrides={name: f"s.{name}" for name in hamiltonian_input_names},
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                hamiltonian_small_weights,
                "hamiltonian_small_weights",
                "DeviceHamiltonianSmallOutputs",
                input_overrides={name: f"s.{name}" for name in hamiltonian_input_names},
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                hamiltonian_eri_weights,
                "hamiltonian_eri_weights",
                "DeviceEriWeightOutput",
                input_overrides={name: f"s.{name}" for name in hamiltonian_input_names},
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                fock_weights,
                "fock_weights",
                "DeviceHamiltonianOutputs",
                input_overrides={name: f"s.{name}" for name in fock_weight_input_names},
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                fock_small_weights,
                "fock_small_weights",
                "DeviceHamiltonianSmallOutputs",
                input_overrides={name: f"s.{name}" for name in fock_weight_input_names},
                kernel_pool=kernel_pool,
            ),
            emit_cuda_program(
                orbital_jvp,
                "orbital_jvp",
                "DeviceOrbitalJvpOutput",
                input_overrides={name: f"s.{name}" for name in orbital_jvp_input_names},
                kernel_pool=kernel_pool,
            ),
            "DeviceIterationOutputs run_iteration_cuda(CudaState& state){return run_iteration(state);}",
            "void run_iteration_reuse_prepare_cuda(CudaState& state){run_iteration_reuse_prepare(state);}",
            "DeviceIterationOutputs run_iteration_reused_cuda(CudaState& state){return run_iteration_reused(state);}",
            "DeviceIterationOutputs run_iteration_prepared_cuda(CudaState& state){return run_iteration_prepared(state);}",
            "void prepare_iteration_contractions(CudaState& state,tensor::CudaContractionContext& context,std::size_t& calls,std::size_t& summands){bind_iteration_prepared(state,context,1,calls,summands);}",
            "DeviceReplayOutputs run_replay_cuda(CudaState& state){return run_replay(state);}",
            "DeviceLambdaOutputs run_lambda_rhs_cuda(CudaState& state){return run_lambda_rhs(state);}",
            "DeviceLambdaOutputs run_lambda_transpose_cuda(CudaState& state){return run_lambda_transpose(state);}",
            "DeviceLambdaOutputs run_lambda_independent_rhs_cuda(CudaState& state){return run_lambda_independent_rhs(state);}",
            "DeviceLambdaOutputs run_lambda_independent_transpose_cuda(CudaState& state){return run_lambda_independent_transpose(state);}",
            "DeviceParameterOutput run_parameter_foo_cuda(CudaState& state){return run_parameter_foo(state);}",
            "DeviceParameterOutput run_parameter_fov_cuda(CudaState& state){return run_parameter_fov(state);}",
            "DeviceParameterOutput run_parameter_fvv_cuda(CudaState& state){return run_parameter_fvv(state);}",
            "DeviceParameterOutput run_parameter_ovov_cuda(CudaState& state){return run_parameter_ovov(state);}",
            "DeviceParameterOutput run_parameter_ovvo_cuda(CudaState& state){return run_parameter_ovvo(state);}",
            "DeviceParameterOutput run_parameter_oovv_cuda(CudaState& state){return run_parameter_oovv(state);}",
            "DeviceParameterOutput run_parameter_ovvv_cuda(CudaState& state){return run_parameter_ovvv(state);}",
            "DeviceParameterOutput run_parameter_ovoo_cuda(CudaState& state){return run_parameter_ovoo(state);}",
            "DeviceParameterOutput run_parameter_oooo_cuda(CudaState& state){return run_parameter_oooo(state);}",
            "DeviceParameterOutput run_parameter_vvvv_cuda(CudaState& state){return run_parameter_vvvv(state);}",
            "DeviceHamiltonianOutputs run_hamiltonian_weights_cuda(CudaState& state){return run_hamiltonian_weights(state);}",
            "DeviceHamiltonianSmallOutputs run_hamiltonian_small_weights_cuda(CudaState& state){return run_hamiltonian_small_weights(state);}",
            "DeviceEriWeightOutput run_hamiltonian_eri_weights_cuda(CudaState& state){return run_hamiltonian_eri_weights(state);}",
            "DeviceHamiltonianOutputs run_fock_weights_cuda(CudaState& state){return run_fock_weights(state);}",
            "DeviceHamiltonianSmallOutputs run_fock_small_weights_cuda(CudaState& state){return run_fock_small_weights(state);}",
            "DeviceOrbitalJvpOutput run_orbital_jvp_cuda(CudaState& state){return run_orbital_jvp(state);}",
            "}",
            "",
        ]
    )


def triples_response_cuda_source() -> str:
    """Emit only the paged triples VJP, sharing the CPU arena/identity contract.

    Keep this translation unit separate from the large CCSD response unit. The
    backend plans must agree before borrowing its generated admission function.
    """
    primal = build_runtime_tile_triples_program(*REPRESENTATIVE, capacity=6)
    vjp = transpose_program(
        primal,
        ("triples_energy",),
        inputs=TRIPLES_RESPONSE_INPUTS,
        max_elements=100_000_000,
    ).program
    cpu = prepare_production(vjp, "cpu")
    program = prepare_production(vjp, "cuda")
    if cpu.logical_hash != program.logical_hash or arena_plan(cpu) != arena_plan(
        program
    ):
        raise ValueError("triples CPU/CUDA response arena or identity diverged")
    return "\n".join(
        [
            "// Generated from the runtime-indexed standard-(T) TensorIR VJP.",
            '#include "cc/triples_response_cuda.cuh"',
            '#include "tensor/cuda_runtime.cuh"',
            "namespace generativeqc::cc::generated {",
            "using generativeqc_tensor::finite;",
            emit_scaled_bilinear("triples_"),
            emit_cuda_program(
                program,
                "triples_response",
                "TriplesResponseOutputs",
                input_overrides={
                    node.attrs["name"]: f"s.inputs.{node.attrs['name']}"
                    for node in program.live_nodes
                    if node.op == "input"
                },
                arena_field="arena",
                state_type="TriplesResponseCudaState",
                batch_dim=True,
                kernel_pool=CudaKernelPool("triples_response"),
            ),
            "TriplesResponseOutputs run_triples_response_cuda(TriplesResponseCudaState& s){return run_triples_response(s);}",
            "std::size_t triples_response_cuda_kernels_per_page(){return "
            + str(sum(node.op != "input" for node in execution_nodes(program)))
            + ";}",
            "}",
            "",
        ]
    )


def _triples_fock_programs(backend: str) -> dict[str, Program]:
    """Share bounded scientific programs and require identical CPU/CUDA layouts."""
    raw = {
        "triples_resolvent": build_runtime_triples_resolvent_program(
            *REPRESENTATIVE, capacity=6
        ),
        **{
            f"triples_{block}_moment": build_triples_fock_moment_program(
                REPRESENTATIVE[0], capacity=6, block=block
            )
            for block in ("oo", "vv")
        },
    }
    result = {}
    for name, program in raw.items():
        cpu = prepare_production(program, "cpu")
        chosen = cpu if backend == "cpu" else prepare_production(program, backend)
        if cpu.logical_hash != chosen.logical_hash or arena_plan(cpu) != arena_plan(
            chosen
        ):
            raise ValueError("triples Fock CPU/CUDA arena or identity diverged")
        result[name] = chosen
    return result


def triples_fock_cpu_header() -> str:
    """Emit bounded resolvent vectors/moments without changing existing CC kernels."""
    programs = _triples_fock_programs("cpu")
    inputs = {
        node.attrs["name"]: node
        for node in programs["triples_resolvent"].live_nodes
        if node.op == "input"
    }
    parts = [
        "// Generated standard-(T) separable Fock resolvent from audited W/V/R3.",
        "#pragma once",
        '#include "generated_rccsd_cpu.hpp"',
        "namespace generativeqc::cc::generated {",
        "struct TriplesResolventInputs {",
        *[
            f"const {'std::int64_t' if node.spec.dtype == 'int64' else 'double'}* {name}{{}};"
            for name, node in sorted(inputs.items())
        ],
        "};",
        "struct TriplesResolventOutputs { const double* x{}; const double* y{}; };",
        "struct TriplesFockMomentInputs { const double* x_left{}; const double* y_left{}; const double* x_right{}; const double* y_right{}; };",
    ]
    for name, program in programs.items():
        vector = name == "triples_resolvent"
        input_type = "TriplesResolventInputs" if vector else "TriplesFockMomentInputs"
        output_type = "TriplesResolventOutputs" if vector else "ParameterOutput"
        parts.extend(
            [
                f'inline constexpr const char* {name}_program_hash="{program.logical_hash}";',
                emit_required_function(
                    program, name + "_arena_elements", batch_dim=True
                ),
                "#ifndef __CUDACC__",
                emit_cpu_function(
                    program,
                    "run_" + name + "_cpu",
                    output_type,
                    signature=f"const {input_type}& inputs",
                    input_overrides={
                        node.attrs["name"]: f"inputs.{node.attrs['name']}"
                        for node in program.live_nodes
                        if node.op == "input"
                    },
                    batch_dim=True,
                ),
                "#endif",
            ]
        )
    return "\n".join([*parts, "}", ""])


def triples_fock_cuda_source() -> str:
    """Emit the same bounded resolvent/moment programs for resident CUDA owners."""
    parts = [
        "// Generated standard-(T) separable Fock resolvent from audited W/V/R3.",
        '#include "cc/triples_fock_response_cuda.cuh"',
        '#include "tensor/cuda_runtime.cuh"',
        "namespace generativeqc::cc::generated {",
        "using generativeqc_tensor::finite;",
    ]
    kernel_pool = CudaKernelPool("triples_fock")
    for name, program in _triples_fock_programs("cuda").items():
        vector = name == "triples_resolvent"
        field = "inputs" if vector else "moments"
        output_type = "TriplesResolventOutputs" if vector else "ParameterOutput"
        parts.extend(
            [
                emit_cuda_program(
                    program,
                    name,
                    output_type,
                    input_overrides={
                        node.attrs["name"]: f"s.{field}.{node.attrs['name']}"
                        for node in program.live_nodes
                        if node.op == "input"
                    },
                    arena_field="arena",
                    state_type="TriplesFockCudaState",
                    batch_dim=True,
                    kernel_pool=kernel_pool,
                ),
                f"{output_type} run_{name}_cuda(TriplesFockCudaState& s){{return run_{name}(s);}}",
                f"std::size_t {name}_cuda_kernel_count(){{return {sum(node.op != 'input' for node in execution_nodes(program))};}}",
            ]
        )
    return "\n".join([*parts, "}", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-header", type=Path)
    parser.add_argument("--cuda-source", type=Path)
    parser.add_argument("--triples-cuda-source", type=Path)
    parser.add_argument("--triples-fock-cpu-header", type=Path)
    parser.add_argument("--triples-fock-cuda-source", type=Path)
    add_cross_size_arena_argument(parser)
    args = parser.parse_args()
    if not any(
        (
            args.cpu_header,
            args.cuda_source,
            args.triples_cuda_source,
            args.triples_fock_cpu_header,
            args.triples_fock_cuda_source,
        )
    ):
        parser.error("select a CPU header or CUDA source output")
    with cross_size_arena_candidate(args.cross_size_arena):
        _emit_requested(args)


def _emit_requested(args: argparse.Namespace) -> None:
    """Keep all outputs in the same storage-selection scope."""
    for path, emit in (
        (args.triples_fock_cpu_header, triples_fock_cpu_header),
        (args.triples_fock_cuda_source, triples_fock_cuda_source),
    ):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(emit(), encoding="utf-8")
    if args.cpu_header:
        args.cpu_header.parent.mkdir(parents=True, exist_ok=True)
        args.cpu_header.write_text(cpu_header(), encoding="utf-8")
    if args.cuda_source:
        args.cuda_source.parent.mkdir(parents=True, exist_ok=True)
        args.cuda_source.write_text(cuda_source(), encoding="utf-8")
    if args.triples_cuda_source:
        args.triples_cuda_source.parent.mkdir(parents=True, exist_ok=True)
        args.triples_cuda_source.write_text(
            triples_response_cuda_source(), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
