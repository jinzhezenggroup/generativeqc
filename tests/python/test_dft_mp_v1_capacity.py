import ast
import json
import os
import py_compile
import subprocess
import sys
from importlib.machinery import SourceFileLoader
from importlib.util import cache_from_source
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from test_stationary_dispatch_contract import (
    assert_dispatch_contract,
    assert_reset_contract,
)
from test_stationary_geometry_resources import (
    assert_native_allocation_contract,
    assert_native_create_contract,
)

from tools.dft_mp_v1 import qualify_capacity
from tools.generativeqc_validation.calculator_admission import force_admission_owner

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = "f" * 40
SPD_CONTRACT_FILES = (
    "src/molecule/basis.cpp",
    "src/molecule/basis.hpp",
    "src/dft/ao_grid.cpp",
    "src/dft/bridge.cpp",
    "python/generativeqc/_stationary_cuda_policies.py",
)
STATIONARY_CUDA_FILES = (
    "python/generativeqc/_stationary_cuda.py",
    "python/generativeqc/_stationary_cuda_policies.py",
    "python/generativeqc/_stationary_cuda_sources.py",
    "python/generativeqc/_stationary_cuda_prepared.py",
    "python/generativeqc/_stationary_cuda_planning.py",
)
PUBLIC_ROUTE_FILES = (
    "python/generativeqc/calculator.py",
    "python/generativeqc/_calculator_execution.py",
    "python/generativeqc/batch.py",
)
GRID_CONTRACT_FILES = (
    "python/generativeqc/ks.py",
    "python/generativeqc_compiler/dft/grid.py",
    "python/generativeqc_compiler/xc/quadrature_cuda.py",
    "src/dft/cuda_quadrature.cu",
    "src/dft/grid.hpp",
    "src/methods/dft_method.cpp",
    "src/methods/dft_method_preparation.cpp",
)


def current_native_identity(marker: str) -> str:
    return qualify_capacity._cpp_block_sha256(
        (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text(), marker
    )


def current_grid_abi_identity() -> str:
    source = (ROOT / "python/generativeqc/ks.py").read_text()
    lowerer = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "native_ks_options"
    )
    return qualify_capacity._source_node_sha256(source, lowerer)


def current_grid_layout_identity() -> str:
    """Report the emitted layout's current source provenance, not a frozen pin."""
    source = (ROOT / "python/generativeqc_compiler/xc/quadrature_cuda.py").read_text()
    assignment = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_LAYOUT"
            for target in node.targets
        )
    )
    return qualify_capacity._source_node_sha256(source, assignment)


def current_python_owner_identity(
    relative: str,
    name: str | None,
    *,
    owner: str | None = None,
    assignment: str | None = None,
) -> str:
    """Verify report provenance against current bytes, not a historical owner pin."""
    source = (ROOT / relative).read_text()
    nodes = ast.parse(source).body
    if owner is not None:
        nodes = next(
            node
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == owner
        ).body
    if name is None:
        from tools.generativeqc_validation.calculator_admission import (
            force_admission_owner,
        )

        execution_path = ROOT / "python/generativeqc/_calculator_execution.py"
        if relative == "python/generativeqc/calculator.py" and execution_path.is_file():
            execution_source = execution_path.read_text()
            node = force_admission_owner(source, extra_sources=(execution_source,))
            source = execution_source
        else:
            node = force_admission_owner(source)
    else:
        node = next(
            node
            for node in nodes
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
    if assignment is not None:
        node = next(
            item
            for item in ast.walk(node)
            if isinstance(item, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == assignment
                for target in item.targets
            )
        )
    return qualify_capacity._source_node_sha256(source, node)


def current_force_promotion_identity() -> str:
    """Bind the force capability receipt to the live publication statement."""
    import test_dft_mp_v1_hybrid_route as route

    source, _, publication = route._nodes()
    return qualify_capacity._source_node_sha256(source, publication)


def report(*, aot_directory: Path | None = None) -> dict:
    return qualify_capacity._build_report(
        ROOT,
        source_sha=SOURCE_SHA,
        aot_directory=aot_directory,
    )


def spd_contract_tree(tmp_path: Path) -> None:
    for relative in SPD_CONTRACT_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            (ROOT / relative).read_text(encoding="utf-8"), encoding="utf-8"
        )


def copy_contract_files(tmp_path: Path, files: tuple[str, ...]) -> None:
    for relative in files:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            (ROOT / relative).read_text(encoding="utf-8"), encoding="utf-8"
        )


def stationary_contract_tree(
    tmp_path: Path,
    source: str | None = None,
    *,
    overrides: dict[str, str] | None = None,
) -> None:
    copy_contract_files(
        tmp_path,
        (
            "src/dft/stationary_gradient_cuda.cuh",
            "src/dft/becke_scaled_policy.hpp",
            "python/generativeqc/_ks_snapshot.py",
            "python/generativeqc/_snapshot_grid_cache.py",
            "python/generativeqc_compiler/method/stationary_resources.py",
            "python/generativeqc_compiler/dft/ao_map_plan.py",
            *STATIONARY_CUDA_FILES,
        ),
    )
    if source is not None:
        target = tmp_path / "python/generativeqc/_stationary_cuda.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    if overrides:
        for relative, content in overrides.items():
            target = tmp_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")


@pytest.mark.parametrize(
    "old,new",
    [
        ("choose(requested_maps)", "choose(True)"),
        ("choose(False)", "choose(True)"),
        ("except ValueError as error:", "except Exception as error:"),
        ("tile_points=tile_points,", "tile_points=1,"),
    ],
)
def test_optional_ao_schedule_contract_executes_capacity_and_failure_policy(
    old: str,
    new: str,
) -> None:
    """Keep no-map, dense fallback, explicit tiles and runtime errors truthful."""
    source = (ROOT / "python/generativeqc/_stationary_cuda_planning.py").read_text()
    tree = ast.parse(source)
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_plan_stationary_optional_ao_schedule"
    )
    original = ast.get_source_segment(source, owner)
    assert original is not None and old in original
    qualify_capacity._optional_ao_schedule_contract(ast.parse(original))
    with pytest.raises(RuntimeError, match="optional AO schedule contract changed"):
        qualify_capacity._optional_ao_schedule_contract(
            ast.parse(original.replace(old, new, 1))
        )


@pytest.mark.parametrize(
    "owner,old,new",
    [
        (
            "_plan_stationary_cuda_tile",
            "min(\n            max(",
            "max(\n            max(",
        ),
        (
            "_plan_stationary_cuda_tile",
            'and bool(getattr(state._source, "density_fitted", False))',
            "and True",
        ),
        (
            "_plan_stationary_cuda_tile",
            'and callable(getattr(state._source, "stationary_integral_device_reserve", None))',
            "and True",
        ),
        (
            "_plan_stationary_cuda_tile",
            "else max(\n            0, available - sum(value.peak_bytes for value in tensor_plans.values())\n        )",
            "else 0",
        ),
        (
            "_plan_stationary_cuda_tile",
            "                aos=n,\n                primitives=basis.nprimitive,",
            "                aos=1,\n                primitives=basis.nprimitive,",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            "preferred_tile_points = 1024",
            "preferred_tile_points = 512",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            "preferred_tile_points = 256",
            "preferred_tile_points = 1024",
        ),
        ("_complete_rks_cuda_gradient_diagnostic", "if large_fitted:", "if True:"),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            "preferred_tile_points = 512",
            "preferred_tile_points = 1024",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            "na >= _AUTO_PHASED_BECKE_MIN_ATOMS",
            "True",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            'and bool(getattr(state._source, "density_fitted", False))',
            "and True",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            'and callable(getattr(state._source, "stationary_integral_device_reserve", None))',
            "and True",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            "> layout.native_geometry_reserve",
            "> max_device_bytes",
        ),
        (
            "_complete_rks_cuda_gradient_diagnostic",
            'else "one_electron_device_peak_bytes",',
            'else "one_electron_host_peak_bytes",',
        ),
    ],
)
def test_fitted_geometry_semantic_contract_rejects_admission_drift(
    tmp_path: Path, owner: str, old: str, new: str
) -> None:
    """A digest refresh cannot silently spend reserves or broaden DF policy."""
    planning_rel = "python/generativeqc/_stationary_cuda_planning.py"
    driver_rel = "python/generativeqc/_stationary_cuda.py"
    planning_source = (ROOT / planning_rel).read_text()
    driver_source = (ROOT / driver_rel).read_text()

    def parse_owner(value: str, name: str) -> ast.FunctionDef:
        return next(
            node
            for node in ast.parse(value).body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )

    qualify_capacity._fitted_geometry_policy_contract(
        parse_owner(planning_source, "_plan_stationary_cuda_tile"),
        parse_owner(driver_source, "_complete_rks_cuda_gradient_diagnostic"),
    )
    relative = planning_rel if owner == "_plan_stationary_cuda_tile" else driver_rel
    source = planning_source if relative == planning_rel else driver_source
    node = parse_owner(source, owner)
    segment = ast.get_source_segment(source, node)
    assert segment is not None and old in segment
    mutated = source.replace(segment, segment.replace(old, new, 1), 1)
    with pytest.raises(RuntimeError, match="fitted geometry .*contract changed"):
        qualify_capacity._fitted_geometry_policy_contract(
            parse_owner(
                mutated if relative == planning_rel else planning_source,
                "_plan_stationary_cuda_tile",
            ),
            parse_owner(
                mutated if relative == driver_rel else driver_source,
                "_complete_rks_cuda_gradient_diagnostic",
            ),
        )
    stationary_contract_tree(tmp_path, overrides={relative: mutated})
    with pytest.raises(RuntimeError, match="fitted geometry .*contract changed"):
        qualify_capacity._source_limits(tmp_path)


@pytest.mark.parametrize(
    "relative,owner,old,new,message",
    [
        (
            "python/generativeqc_compiler/method/stationary_resources.py",
            "stationary_native_pair_reserve",
            "91 * aos",
            "58 * aos",
            "geometry-resource contract changed: paired native reserve",
        ),
        (
            "python/generativeqc/_ks_snapshot.py",
            "stationary_integral_device_reserve",
            "self.check_current()",
            "pass",
            "native KS snapshot functional contract changed",
        ),
        (
            "python/generativeqc/_ks_snapshot.py",
            "stationary_integral_device_reserve",
            "if not self.density_fitted:",
            "if False:",
            "native KS snapshot functional contract changed",
        ),
        (
            "python/generativeqc_compiler/method/stationary_resources.py",
            "stationary_fitted_integral_reserve",
            "+ 16 * aos * aos",
            "+ 8 * aos * aos",
            "geometry-resource contract changed",
        ),
        (
            "python/generativeqc_compiler/method/stationary_resources.py",
            "stationary_fitted_integral_reserve",
            "+ 192 * atoms",
            "+ 96 * atoms",
            "geometry-resource contract changed",
        ),
    ],
)
def test_fitted_geometry_provider_contract_rejects_reserve_drift(
    tmp_path: Path, relative: str, owner: str, old: str, new: str, message: str
) -> None:
    source = (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    stationary_contract_tree(tmp_path, source)
    qualify_capacity._source_limits(tmp_path)
    target = tmp_path / relative
    source = target.read_text()
    node = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == owner
    )
    segment = ast.get_source_segment(source, node)
    assert segment is not None and segment.count(old) == 1
    target.write_text(source.replace(segment, segment.replace(old, new, 1), 1))
    with pytest.raises(RuntimeError, match=message):
        qualify_capacity._source_limits(tmp_path)


def test_frozen_capacity_report_uses_actual_basis_and_grid_identities() -> None:
    result = report()

    assert result["schema"] == "generativeqc.dft-mp-v1.stationary-capacity.v2"
    assert result["source"]["sha"] == SOURCE_SHA
    assert result["source"]["runtime_owner_sha256"]["src/molecule/basis.hpp"] == (
        qualify_capacity._lf_sha256((ROOT / "src/molecule/basis.hpp").read_bytes())
    )
    assert result["source"]["qualifier_sha256"] == qualify_capacity._lf_sha256(
        (ROOT / "tools/dft_mp_v1/qualify_capacity.py").read_bytes()
    )
    assert result["source"]["imported_module_sha256"][
        "generativeqc_compiler.dft.ao"
    ] == qualify_capacity._lf_sha256(
        (ROOT / "python/generativeqc_compiler/dft/ao.py").read_bytes()
    )
    assert result["contract"] == {
        "id": "DFT-MP-v1",
        "version": "1.0.0",
        "sha256": "de6c847b1ed93e537c1422679ae3df53a4cca3cd13e7268483e419afbf2faa00",
    }

    assert result["basis"]["manifest_ao_counts_match"] is True
    assert result["basis"]["basis_pack_sha256_match"] is True
    assert result["basis"]["packed_capacity_definition"] == (
        "np.empty(3 * self.natom + 2 * self.nprimitive + 16 * self.nao)"
    )
    assert result["basis"]["numeric_capacity_definition"] == (
        "2 * self.packed.nbytes + 32 * self.natom + "
        "32 * len(self.shells) + 16 * self.nprimitive"
    )
    basis_source = (ROOT / "src/molecule/basis.cpp").read_text()
    assert result["basis"]["spd_expansion_contract_sha256"] == (
        qualify_capacity._source_span_sha256(
            basis_source,
            begin="std::vector<CartesianComponent> cartesian_components",
            end="  if (l == 3)",
            label="native s/p/d expansion",
        )
    )
    assert result["basis"]["sparse_spherical_component_terms"] == {
        "s": 1,
        "p": 3,
        "d": 8,
    }
    assert result["basis"]["ao_packer_contract_sha256"] == (
        qualify_capacity._source_span_sha256(
            (ROOT / "src/dft/ao_grid.cpp").read_text(),
            begin="AoBasis::AoBasis(",
            end="void AoBasis::evaluate(",
            label="native packed-AO",
        )
    )
    assert result["basis"]["ao_pack_bridge_contract_sha256"] == (
        qualify_capacity._source_span_sha256(
            (ROOT / "src/dft/bridge.cpp").read_text(),
            begin="GENERATIVEQC_API int generativeqc_grid_basis_create_v1",
            end="GENERATIVEQC_API int generativeqc_grid_ao_v1",
            label="native AO pack bridge",
        )
    )
    assert result["basis"]["native_ao_constructor_contract_sha256"] == (
        current_python_owner_identity(
            "python/generativeqc_compiler/dft/ao.py", "__init__", owner="NativeAO"
        )
    )
    assert result["basis"]["basis_snapshot_contract_sha256"] == (
        current_python_owner_identity(
            "python/generativeqc/_model_resolution.py", "snapshot_basis"
        )
    )
    assert result["basis"]["basis_shell_expansion_contract_sha256"] == (
        current_python_owner_identity(
            "python/generativeqc/basis.py", "shells_for", owner="BasisSet"
        )
    )
    calculator_source = (ROOT / "python/generativeqc/_calculator_native.py").read_text()
    calculator_functions = {
        node.name: node
        for node in ast.walk(ast.parse(calculator_source))
        if isinstance(node, ast.FunctionDef)
    }
    for field, owner in (
        ("calculator_shell_forwarding_contract_sha256", "_shells_for_atoms"),
        ("native_system_basis_forwarding_contract_sha256", "_create_native_system"),
    ):
        assert result["basis"][field] == qualify_capacity._source_node_sha256(
            calculator_source, calculator_functions[owner]
        )
    assert result["basis"]["production_shell_expansion"] == (
        "snapshot_basis('def2-svp', 'spherical').shells_for(atoms)"
    )
    assert result["basis"]["stationary_layout_contract_sha256"] == (
        current_python_owner_identity(
            "python/generativeqc/_stationary_cuda_policies.py", "_layout"
        )
    )
    assert result["basis"]["native_spherical_ao_count_contract_sha256"] == (
        qualify_capacity._source_span_sha256(
            basis_source,
            begin="std::size_t ao_count(",
            end="std::size_t cartesian_ao_count(",
            label="native spherical AO count",
        )
    )
    basis_header = (ROOT / "src/molecule/basis.hpp").read_text()
    assert result["basis"]["native_shell_ao_count_contract_sha256"] == (
        qualify_capacity._cpp_block_sha256(
            basis_header, "[[nodiscard]] constexpr std::size_t shell_ao_count("
        )
    )
    assert result["basis"]["native_cartesian_shell_count_contract_sha256"] == (
        qualify_capacity._cpp_block_sha256(
            basis_header, "[[nodiscard]] constexpr std::size_t cartesian_count("
        )
    )
    assert result["grid"] == {
        "source_only_molecular_grid_sha256": current_python_owner_identity(
            "python/generativeqc_compiler/dft/grid.py",
            "__post_init__",
            owner="MolecularGrid",
        ),
        "public_grid_abi_sha256": (current_grid_abi_identity()),
        "native_grid_abi_sha256": qualify_capacity._source_span_sha256(
            (ROOT / "src/methods/dft_method_preparation.cpp").read_text(),
            begin="dft::GridSpec ks_grid_options(",
            end="void validate_ks_spin_state(",
            label="native GridSpec ABI lowerer",
        ),
        "generated_quadrature_layout_sha256": current_grid_layout_identity(),
        "native_cuda_grid_sha256": qualify_capacity._source_span_sha256(
            (ROOT / "src/dft/cuda_quadrature.cu").read_text(),
            begin="MolecularGrid MolecularGrid::from_cuda(",
            end="}  // namespace generativeqc::dft",
            label="native CUDA grid",
        ),
        "native_cuda_grid_route_sha256": qualify_capacity._cpp_block_sha256(
            (ROOT / "src/methods/dft_method.cpp").read_text(),
            "dft::MolecularGrid ks_molecular_grid(",
        ),
        "native_grid_point_count_sha256": qualify_capacity._source_span_sha256(
            (ROOT / "src/dft/grid.hpp").read_text(),
            begin="  std::size_t point_count()",
            end="  const std::vector<double>& points()",
            label="native grid point-count publication",
        ),
        "point_count_definition": (
            "atom_count * radial_points * angular_polar * angular_azimuth"
        ),
    }
    assert result["public_route"] == {
        "whole_grid_work_limits": {"grid_points": None, "grid_pair_visits": None},
        "registry_manifest_sha256": qualify_capacity._lf_sha256(
            (ROOT / "manifests/public_methods.json").read_bytes()
        ),
        "semilocal_force_predicate_sha256": current_python_owner_identity(
            "python/generativeqc/calculator.py",
            None,
            owner="Calculator",
            assignment="semilocal_force",
        ),
        "global_hybrid_force_predicate_sha256": current_python_owner_identity(
            "python/generativeqc/calculator.py",
            None,
            owner="Calculator",
            assignment="cuda_hybrid_force",
        ),
        "force_capability_promotion_sha256": current_force_promotion_identity(),
        "cuda_force_method_sha256": current_python_owner_identity(
            "python/generativeqc/batch.py",
            "_public_dft_cuda_force",
            owner="PreparedBatch",
        ),
        "prepared_aot_selection_sha256": current_python_owner_identity(
            "python/generativeqc/_stationary_cuda_prepared.py",
            "ensure",
            owner="PreparedStationaryCudaExecution",
        ),
    }

    cases = {item["id"]: item for item in result["cases"]}
    assert set(cases) == {
        "ace_glygly_nme",
        "benzene",
        "caffeine",
        "o2",
        "oh",
        "water",
        "water_dimer",
        "water8",
        "water16",
        "water32",
    }
    assert cases["water8"]["shape"] == {
        "atom_count": 24,
        "ao_count_spherical": 192,
        "shell_count": 96,
        "basis_primitive_count": 176,
        "ao_primitive_count_peak": 5,
        "component_primitive_sum": 328,
        "grid_points": 1_990_656,
    }
    assert cases["water16"]["shape"]["ao_count_spherical"] == 384
    assert cases["water32"]["shape"]["ao_count_spherical"] == 768
    assert cases["caffeine"]["shape"]["ao_count_spherical"] == 246
    assert cases["ace_glygly_nme"]["shape"]["ao_count_spherical"] == 247
    assert cases["water32"]["identities"]["grid"] == (
        "462361d06e44c372a4b116599ecde2e4bf6b6bd4416f26fea2f3b47fa6cb0ece"
    )
    assert cases["water8"]["identities"]["changed_input_sha256"] == (
        "5c2813a5e647040a55cc6e4fc7f4879759c896c906e53bed49472e73dd7e5d69"
    )
    assert cases["water8"]["identities"]["changed_grid"] == (
        "f0f51a6ba5dd355d91f95b0bdcd5d0354b889b3a257a7970c39aaf7c3ce36c0d"
    )
    assert all(item["identities"]["basis"] for item in cases.values())


def test_qualifier_and_dependencies_use_current_source_not_stale_bytecode(
    tmp_path: Path,
) -> None:
    source = tmp_path / "stale_fixture.py"
    bytecode = Path(cache_from_source(str(source)))
    bytecode.parent.mkdir()
    source.write_text("VALUE = 'stale'\n", encoding="utf-8")
    py_compile.compile(
        str(source),
        cfile=str(bytecode),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    source.write_text("VALUE = 'current'\n", encoding="utf-8")

    stale_module = ModuleType("stale_fixture")
    SourceFileLoader("stale_fixture", str(source)).exec_module(stale_module)
    assert stale_module.VALUE == "stale"  # type: ignore[attr-defined]

    current_module = ModuleType("current_fixture")
    qualify_capacity._DftMpSourceOnlyLoader("current_fixture", str(source)).exec_module(
        current_module
    )
    assert current_module.VALUE == "current"  # type: ignore[attr-defined]


def test_report_exposes_exact_first_gate_and_all_losing_work() -> None:
    result = report()
    cases = {item["id"]: item for item in result["cases"]}

    assert result["admission_limits"]["phased_becke_auto_min_atoms"] == 48
    assert result["admission_limits"]["native_owner_capacity"] == {
        "atom_count": (1 << 63) - 1,
        "ao_count": (1 << 63) - 1,
        "basis_primitive_count": (1 << 63) - 1,
    }
    assert result["admission_limits"]["ao_task_fallback_capacity"] == {
        "atom_count": 32,
        "ao_count": 128,
        "basis_primitive_count": 4096,
    }
    assert result["admission_limits"]["primitive_records"] == 16_000_000
    assert (
        result["admission_limits"]["primitive_records_scope"]
        == "per_native_page_on_ao_task_fallback_only"
    )
    assert result["admission_limits"]["primitive_logical_metric_limit"] == (2**64 - 1)
    assert result["admission_limits"]["primitive_page_budget_bindings"] == [
        "max_primitive_records",
        "max_primitive_records",
    ]
    assert result["admission_limits"]["fixed_task_capacity_definition"] == (
        "min(integral_terms, primitive_tile)"
    )
    assert result["admission_limits"]["primitive_page_execution_definition"] == (
        "task_executor.execute_pages(domain, submit_page)"
    )
    stationary_source = (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    stationary_tree = ast.parse(stationary_source)
    planning_source = (
        ROOT / "python/generativeqc/_stationary_cuda_planning.py"
    ).read_text()
    planning_tree = ast.parse(planning_source)
    layout = next(
        node
        for node in planning_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_StationaryCudaTileLayout"
    )
    endpoint_owner = next(
        node
        for node in stationary_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_complete_rks_cuda_gradient_diagnostic"
    )
    submit_page = next(
        node
        for node in ast.walk(endpoint_owner)
        if isinstance(node, ast.FunctionDef) and node.name == "submit_page"
    )
    stationary_py = "python/generativeqc/_stationary_cuda.py"
    policies_py = "python/generativeqc/_stationary_cuda_policies.py"
    sources_py = "python/generativeqc/_stationary_cuda_sources.py"
    prepared_py = "python/generativeqc/_stationary_cuda_prepared.py"
    planning_py = "python/generativeqc/_stationary_cuda_planning.py"
    assert result["admission_limits"]["primitive_page_contract_sha256"] == {
        "density_jet_policy_sha256": current_python_owner_identity(
            policies_py, "_stationary_density_jet_count"
        ),
        "restricted_point_policy_sha256": current_python_owner_identity(
            policies_py, "_resolve_restricted_point_policy"
        ),
        "kind_table_sha256": current_python_owner_identity(
            sources_py, "_kind_table", owner="_CudaSources"
        ),
        "component_arrays_sha256": current_python_owner_identity(
            sources_py, "_component_arrays", owner="_CudaSources"
        ),
        "component_page_sha256": current_python_owner_identity(
            sources_py, "_component_integral_page", owner="_CudaSources"
        ),
        "descriptor_packer_sha256": current_python_owner_identity(
            sources_py, "_pack_integral_descriptors", owner="_CudaSources"
        ),
        "exact_ao_map_resources_sha256": qualify_capacity._lf_sha256(
            (ROOT / "python/generativeqc_compiler/dft/ao_map_plan.py").read_bytes()
        ),
        "becke_scaled_policy_sha256": qualify_capacity._lf_sha256(
            (ROOT / "src/dft/becke_scaled_policy.hpp").read_bytes()
        ),
        "native_becke_normalize_dispatch_sha256": current_native_identity(
            "void launch_phased_becke_normalize("
        ),
        "native_becke_binary_scaled_metrics_sha256": current_native_identity(
            "int stationary_becke_binary_scaled_metrics_v1("
        ),
        "geometry_resources_sha256": qualify_capacity._lf_sha256(
            (
                ROOT / "python/generativeqc_compiler/method/stationary_resources.py"
            ).read_bytes()
        ),
        "public_wrapper_sha256": current_python_owner_identity(
            stationary_py, "complete_rks_cuda_gradient_diagnostic"
        ),
        "ordinary_tile_layout_sha256": qualify_capacity._source_node_sha256(
            planning_source, layout
        ),
        "phased_becke_policy_sha256": current_python_owner_identity(
            policies_py, "_resolve_phased_becke_policy"
        ),
        "becke_primitive_policy_sha256": current_python_owner_identity(
            policies_py, "_resolve_becke_primitive_policy"
        ),
        "becke_zero_seed_policy_sha256": current_python_owner_identity(
            policies_py, "_resolve_becke_zero_seed_policy"
        ),
        "metric_delta_sha256": current_python_owner_identity(
            prepared_py, "_metric_delta"
        ),
        "metrics_sha256": current_python_owner_identity(
            sources_py, "metrics", owner="_CudaSources"
        ),
        "ordinary_tile_resources_sha256": current_python_owner_identity(
            planning_py, "_plan_stationary_cuda_tile"
        ),
        "initializer_sha256": current_python_owner_identity(
            sources_py, "__init__", owner="_CudaSources"
        ),
        "flush_sha256": current_python_owner_identity(
            sources_py, "flush", owner="_CudaSources"
        ),
        "bulk_sha256": current_python_owner_identity(
            sources_py, "integral_page", owner="_CudaSources"
        ),
        "scalar_sha256": current_python_owner_identity(
            sources_py, "_append_task", owner="_CudaSources"
        ),
        "component_integral_sha256": current_python_owner_identity(
            sources_py, "integral", owner="_CudaSources"
        ),
        "nuclear_sha256": current_python_owner_identity(
            sources_py, "nuclear_all", owner="_CudaSources"
        ),
        "geometry_sha256": current_python_owner_identity(
            sources_py, "geometry", owner="_CudaSources"
        ),
        "finish_span_sha256": current_python_owner_identity(
            sources_py, "finish_span", owner="_CudaSources"
        ),
        "component_mode_sha256": current_python_owner_identity(
            policies_py, "_component_mode"
        ),
        "executor_sha256": current_python_owner_identity(
            policies_py, "execute_pages", owner="_BoundedStationaryTaskExecutor"
        ),
        "submit_page_sha256": qualify_capacity._source_node_sha256(
            stationary_source, submit_page
        ),
        "endpoint_owner_sha256": current_python_owner_identity(
            stationary_py, "_complete_rks_cuda_gradient_diagnostic"
        ),
        "ao_map_reserve_sha256": current_python_owner_identity(
            planning_py, "_stationary_ao_map_reserve"
        ),
        "device_ao_map_reserve_sha256": current_python_owner_identity(
            planning_py, "_stationary_device_ao_map_reserve"
        ),
        "resident_ao_cache_sha256": current_python_owner_identity(
            planning_py, "_stationary_resident_ao_cache"
        ),
        "native_owner_sha256": current_native_identity("struct Owner {"),
        "native_allocation_sha256": current_native_identity("size_t allocation("),
        "native_create_sha256": current_native_identity("int stationary_create("),
        "native_reset_sha256": current_native_identity("int stationary_reset("),
        "native_geometry_reset_sha256": current_native_identity(
            "int stationary_geometry_reset("
        ),
        "native_phased_becke_input_sha256": current_native_identity(
            "PhasedBeckeInput phased_input("
        ),
        "native_becke_zero_seed_configuration_sha256": current_native_identity(
            "int stationary_configure_becke_zero_seed_v1("
        ),
        "native_becke_zero_seed_metrics_sha256": current_native_identity(
            "int stationary_becke_zero_seed_metrics_v1("
        ),
        "native_tasks_sha256": current_native_identity("int stationary_tasks("),
        "native_nuclear_sha256": current_native_identity("int stationary_nuclear_all("),
        "native_geometry_ao_map_sha256": current_native_identity(
            "bool valid_geometry_ao_map("
        ),
        "native_geometry_external_sha256": current_native_identity(
            "int stationary_geometry_external("
        ),
        "native_geometry_enqueue_sha256": current_native_identity(
            "int stationary_geometry_enqueue("
        ),
        "native_geometry_route_sha256": current_native_identity(
            "int stationary_geometry("
        ),
        "native_launch_geometry_sha256": current_native_identity(
            "void launch_geometry("
        ),
        "native_configure_becke_sha256": current_native_identity(
            "int stationary_configure_becke("
        ),
        "native_metrics_sha256": current_native_identity("int stationary_metrics("),
        "native_becke_primitive_admission_sha256": current_native_identity(
            "int stationary_configure_becke_primitive_v1("
        ),
        "native_becke_normalized_adjoint_sha256": current_native_identity(
            "int stationary_configure_becke_normalized_adjoint_v1("
        ),
        "native_becke_primitive_metrics_sha256": current_native_identity(
            "int stationary_becke_primitive_metrics_v1("
        ),
        "native_phased_becke_allocation_sha256": current_native_identity(
            "size_t phased_allocation("
        ),
        "native_phased_becke_admission_sha256": current_native_identity(
            "int stationary_configure_phased_becke_v1("
        ),
        "native_becke_normalize_configuration_sha256": current_native_identity(
            "int stationary_configure_becke_normalize_v1("
        ),
        "native_becke_normalize_metrics_sha256": current_native_identity(
            "int stationary_becke_normalize_metrics_v1("
        ),
        "native_becke_phase_metrics_sha256": current_native_identity(
            "int stationary_becke_phase_metrics_v1("
        ),
        "native_becke_phase_profile_sha256": current_native_identity(
            "int stationary_becke_phase_profile_v1("
        ),
        "native_profile_sha256": current_native_identity("int stationary_profile("),
        "native_finish_span_sha256": current_native_identity(
            "int stationary_finish_span("
        ),
    }
    assert result["admission_limits"]["primitive_records_definition"] == (
        "(1 + int(has_exchange)) * primitive_sum ** 4 + "
        "(na + 2) * primitive_sum ** 2 + na * (na - 1) // 2"
    )
    assert result["admission_limits"]["grid_pair_visits_definition"] == (
        "grid_work.grid_pair_visits"
    )
    assert result["admission_limits"]["grid_derivative_order_definition"] == (
        "'sigma' in ingredients"
    )
    assert result["admission_limits"]["method_ir_definition"] == (
        "state._source.method_ir"
    )
    assert result["admission_limits"]["functional_lowering_definition"] == (
        "int(state._source.metadata[6])"
    )
    assert result["admission_limits"]["functional_ingredients_definition"] == (
        "state._source.functional.ingredients"
    )
    assert result["admission_limits"]["snapshot_functional_contract_sha256"] == {
        "stationary_integral_device_reserve_sha256": (
            current_python_owner_identity(
                "python/generativeqc/_ks_snapshot.py",
                "stationary_integral_device_reserve",
                owner="NativeKsSnapshot",
            )
        ),
        "init_sha256": current_python_owner_identity(
            "python/generativeqc/_ks_snapshot.py", "__init__", owner="NativeKsSnapshot"
        ),
        "decode_sha256": current_python_owner_identity(
            "python/generativeqc/_ks_snapshot.py", "decode", owner="NativeKsSnapshot"
        ),
        "grid_cache_sha256": qualify_capacity._lf_sha256(
            (ROOT / "python/generativeqc/_snapshot_grid_cache.py").read_bytes()
        ),
    }
    assert result["admission_limits"]["grid_plan_definition"] == (
        "plan_tiles(basis, backend='cuda', order=2 if needs_first else 1, "
        "tile_points=tile_points, active_ao_capacity=n if reserve_active_ao else None, "
        "features_only=features_only, budget_bytes=max_device_bytes)"
    )
    assert result["admission_limits"]["source_resources_definition"].startswith(
        "plan_stationary_cuda_resources(atoms=na"
    )
    assert result["admission_limits"]["source_bytes_definition"] == (
        "source_resources.allocation_bytes"
    )
    assert result["admission_limits"]["host_bound_definition"].startswith(
        "grid_plan.host_bytes + 8 * (82 * primitive_tile"
    )
    assert result["admission_limits"]["available_device_bytes_definition"] == (
        "max_device_bytes - grid_plan.peak_bytes - minimum_source_bytes"
    )
    assert result["admission_limits"]["additional_device_admission"] == (
        "minimum_additional_device_bytes < additional_device_budget and additional_device_peak_bound <= additional_device_budget"
    )
    assert result["admission_limits"]["gate_order"] == [
        "native_owner_capacity",
        "native_integral_provider_required",
        "primitive_logical_metric_range",
        "grid_work_capacity",
        "grid_point_work_budget",
        "grid_pair_work_budget",
        "pending_grid_pair_budget",
        "additional_device_budget",
        "additional_host_budget",
        "native_integral_result_required",
        "primitive_descriptor_page_budget",
    ]
    assert result["admission_limits"]["gate_predicates"] == {
        "primitive_metric_range": "records > np.iinfo(np.uint64).max",
        "additional_device": "available <= 0",
        "additional_host": "host_bound > max_host_bytes",
    }
    assert result["admission_limits"]["tile_points"] == 256
    assert result["admission_limits"]["primitive_tile"] == 4096
    assert result["admission_limits"]["integral_terms"] == 32
    assert result["admission_limits"]["diagnostic_work_limits"] == {
        "grid_points": 1_000_000,
        "grid_pair_visits": 100_000_000,
    }
    assert result["admission_limits"]["public_work_limits"] == {
        "grid_points": None,
        "grid_pair_visits": None,
    }
    assert result["admission_limits"]["pending_grid_tiles"] == 64
    assert result["admission_limits"]["pending_grid_pair_visits"] == 100_000_000

    assert cases["water8"]["requirements"]["primitive_records"] == 23_151_431_572
    assert cases["water16"]["requirements"]["primitive_records"] == 370_399_663_720
    assert cases["water32"]["requirements"]["primitive_records"] == 5_926_219_028_944
    assert all(
        case["requirements"]["primitive_descriptor_peak_records"] == 625
        for case in cases.values()
    )
    assert cases["caffeine"]["requirements"]["grid_pair_visits"] == 1_098_842_388
    assert cases["ace_glygly_nme"]["requirements"]["grid_pair_visits"] == 1_401_753_925

    # Public complete-grid admission is separate from the still-bounded private
    # diagnostic defaults and does not claim native provider execution succeeded.
    assert all(
        case["admission"]["outcome"] == "passes_static_stationary_caps"
        for case in cases.values()
    )
    assert all(case["admission"]["first_blocker"] is None for case in cases.values())
    for case_name in ("water8", "water16", "water32", "caffeine", "ace_glygly_nme"):
        requirement = cases[case_name]["requirements"]["native_integral_admission"]
        assert requirement["required"] is True
        assert requirement["provider_and_budget_qualification"] == "NOT_RUN"
        assert (
            "cannot use AO-task fallback"
            in requirement["enlarged_domain_failure_behavior"]
        )
    assert (
        cases["benzene"]["requirements"]["native_integral_admission"]["required"]
        is False
    )
    assert (
        cases["benzene"]["diagnostic_admission"]["first_blocker"]["gate"]
        == "grid_pair_work_budget"
    )
    for sentinel in ("water", "oh", "o2", "water_dimer"):
        assert cases[sentinel]["diagnostic_admission"]["first_blocker"] is None
    water32_gates = [
        item["gate"] for item in cases["water32"]["diagnostic_admission"]["failures"]
    ]
    assert water32_gates == ["grid_point_work_budget", "grid_pair_work_budget"]
    assert cases["water32"]["requirements"]["grid_work_plan"] == {
        "grid_points": 7_962_624,
        "tile_points": 256,
        "tile_count": 31_104,
        "chunk_points": 10_752,
        "chunk_count": 741,
        "grid_pair_visits": 72_619_135_440,
        "chunk_pair_visits": 98_058_240,
    }


def test_report_covers_every_required_fp64_force_row_and_aot_route(
    tmp_path: Path,
) -> None:
    result = report()
    rows = result["rows"]

    assert len(rows) == 35
    assert result["summary"] == {
        "required_fp64_force_rows": 35,
        "required_semilocal_fp64_force_rows": 22,
        "statically_blocked_rows": 0,
        "rows_passing_static_stationary_caps": 35,
        "scientific_qualification": "NOT_RUN",
    }
    assert {row["method"] for row in rows} == {
        "lda",
        "pbe",
        "r2scan",
        "pbe0",
        "b3lyp",
    }
    assert {row["product"] for row in rows} == {"energy+analytic_forces"}
    assert all(row["required"] is True for row in rows)
    assert all(row["public_capability"]["forces"] is True for row in rows)
    assert {
        row["public_capability"]["selector_contract"]["selector"] for row in rows
    } == {
        "lda-rks",
        "lda-uks",
        "pbe-rks",
        "pbe-uks",
        "r2scan-rks",
        "r2scan-uks",
        "pbe0-rks",
        "pbe0-uks",
        "b3lyp-rks",
        "b3lyp-uks",
    }
    assert all(
        row["public_capability"]["selector_contract"]["stationary_plan_identity"]
        == row["stationary_plan"]["identity"]
        for row in rows
    )
    for row in rows:
        route = row["public_route"]
        assert route["scientific_runtime_compilation_required"] is False
        assert row["packaged_aot"]["selected_by_public_route"] is True
        assert route["selection"] == "all-electron packaged stationary CUDA"
        assert route["missing_aot_behavior"] == "fail closed; no NVCC fallback"
    assert all(row["packaged_aot"]["source_package_declared"] is True for row in rows)
    package = dict(result["stationary_aot_source_package"])
    assert len(bytes.fromhex(package.pop("cmake_contract_sha256"))) == 32
    assert package == {
        "profiles": [
            "lda_rks",
            "lda_uks",
            "pbe_rks",
            "pbe_uks",
            "r2scan_rks",
            "r2scan_uks",
            "pbe0_rks",
            "pbe0_uks",
            "b3lyp_rks",
            "b3lyp_uks",
            "m06_2x_rks",
            "m06_2x_uks",
            "mn15_rks",
            "mn15_uks",
            "wb97mv_rks",
            "wb97mv_uks",
            "gqc_rxn3c_rks",
            "gqc_rxn3c_uks",
        ],
        "component_domain": "spd",
    }
    assert all(
        row["packaged_aot"]["binary_verification"]["status"] == "not_checked"
        for row in rows
    )

    pbe_uks = next(row for row in rows if row["id"] == "pbe/uks/oh/fp64_energy_forces")
    assert pbe_uks["packaged_aot"]["name"] == "pbe_uks_spd"
    assert pbe_uks["packaged_aot"]["contract_identity"]
    assert pbe_uks["stationary_plan"]["source_names"] == [
        "one_electron",
        "coulomb",
        "xc_ao",
        "xc_grid",
        "xc_weight",
        "overlap_pulay",
        "nuclear",
    ]

    b3lyp_uks = next(
        row for row in rows if row["id"] == "b3lyp/uks/oh/fp64_energy_forces"
    )
    assert b3lyp_uks["packaged_aot"]["name"] == "b3lyp_uks_spd"
    assert "exact_exchange" in b3lyp_uks["stationary_plan"]["source_names"]
    b3lyp_contract = b3lyp_uks["public_capability"]["selector_contract"]
    assert b3lyp_contract["registry_selector"] == "pbe-uks"
    assert b3lyp_contract["coefficients"] == [1.0, 1.0, -0.2]
    assert b3lyp_contract["exchange"] == [
        {
            "operator": "full-range",
            "coefficient": "1/5",
            "omega": "0",
            "fock_coefficient": "-1/5",
        }
    ]

    pbe0_rks = next(
        row for row in rows if row["id"] == "pbe0/rks/water/fp64_energy_forces"
    )
    assert pbe0_rks["packaged_aot"]["name"] == "pbe0_rks_spd"
    pbe0_contract = pbe0_rks["public_capability"]["selector_contract"]
    assert pbe0_contract["registry_selector"] == "pbe-rks"
    assert pbe0_contract["coefficients"] == [0.75, 1.0, -0.125]

    b3lyp_benzene = next(
        row for row in rows if row["id"] == "b3lyp/rks/benzene/fp64_energy_forces"
    )
    assert b3lyp_benzene["admission"]["outcome"] == "passes_static_stationary_caps"
    assert b3lyp_benzene["admission"]["first_blocker"] is None

    water32 = next(
        row for row in rows if row["id"] == "pbe/rks/water32/fp64_energy_forces"
    )
    # The grid's bounded lowering descriptor/selection reservation is host
    # storage, included in both the grid peak and the additional host bound.
    grid_binding_host_bytes = 32 << 10
    assert water32["resource_requirements"]["additional_device_peak_bound"] == (
        356_801_792
        + 48 * (96 * 95 // 2)
        + 4_901_696
        + 39_755_392
        + 8 * (2 * 96 + 1)  # Immutable atom offsets and partition radii.
        + grid_binding_host_bytes
        - 84_953_088  # Unused indexed host and aligned device staging.
    )
    assert water32["resource_requirements"][
        "stationary_center_geometry_bytes"
    ] == 48 * (96 * 95 // 2)
    assert water32["resource_requirements"]["additional_host_numeric_bound"] == (
        192_187_488
        + 4_901_696
        + grid_binding_host_bytes
        + 8 * (48 * 4096 + 7 * 768)
        - 8 * (12 * 768**2 + 2 * 768)
    )
    assert water32["resource_requirements"]["additional_device_budget"] == 512 << 20
    assert water32["resource_requirements"]["additional_host_budget"] == 256 << 20

    missing = report(aot_directory=tmp_path)
    missing_rows = missing["rows"]
    assert all(
        row["packaged_aot"]["binary_verification"]["status"] == "missing_or_invalid"
        for row in missing_rows
    )
    assert all(
        "missing packaged stationary CUDA artifact"
        in row["packaged_aot"]["binary_verification"]["detail"]
        for row in missing_rows
    )


@pytest.mark.parametrize("atoms", [24, 47, 48, 96])
def test_method_resources_reserves_automatic_phased_becke_bytes(atoms: int) -> None:
    """The dry report must charge the same optional storage as the endpoint."""
    limits = qualify_capacity._source_limits(ROOT)
    basis = SimpleNamespace(
        natom=atoms,
        nao=8 * atoms,
        nprimitive=16 * atoms,
        numeric_bytes=10_000,
        packed=SimpleNamespace(size=1000),
    )
    memory, plan = qualify_capacity._method_resources(
        basis, atom_count=atoms, functional=0, spin="unpolarized", limits=limits
    )
    points = limits["tile_points"]
    pairs = atoms * (atoms - 1) // 2
    phase_bytes = (
        8 * (4 * pairs * points + (12 * atoms + 2) * points + pairs)
        if atoms >= 48
        else 0
    )
    base_bytes = qualify_capacity.stationary_cuda_allocation_bytes(
        atoms=atoms,
        aos=basis.nao,
        primitives=basis.nprimitive,
        points=points,
        tasks=limits["primitive_tile"],
        spins=plan.spin_blocks,
        sources=len(qualify_capacity.stationary_runtime_sources(plan)),
        geometry_lanes=points,
        cache_center_geometry=True,
    )
    assert memory["stationary_source_bytes"] == base_bytes + phase_bytes
    assert memory["stationary_phased_becke_bytes"] == phase_bytes
    assert memory["stationary_geometry_lanes"] == points
    assert memory["additional_device_peak_bound"] == (
        memory["grid_tile_peak_bytes"]
        + base_bytes
        + phase_bytes
        + memory["stationary_native_pair_reserve_bytes"]
    )
    assert memory["native_integral_device_budget"] == (
        limits["additional_device_bytes"]
        - memory["grid_tile_peak_bytes"]
        - base_bytes
        - phase_bytes
    )


@pytest.mark.parametrize("atoms", [48, 96])
@pytest.mark.parametrize("spare", [-1, 0, 1])
def test_method_resources_retains_exact_phase_budget_fallback(
    atoms: int, spare: int
) -> None:
    limits = qualify_capacity._source_limits(ROOT)
    basis = SimpleNamespace(
        natom=atoms,
        nao=8 * atoms,
        nprimitive=16 * atoms,
        numeric_bytes=10_000,
        packed=SimpleNamespace(size=1000),
    )
    memory, plan = qualify_capacity._method_resources(
        basis, atom_count=atoms, functional=0, spin="unpolarized", limits=limits
    )
    points = limits["tile_points"]
    pairs = atoms * (atoms - 1) // 2
    phase_bytes = 8 * (4 * pairs * points + (12 * atoms + 2) * points + pairs)
    base_bytes = qualify_capacity.stationary_cuda_allocation_bytes(
        atoms=atoms,
        aos=basis.nao,
        primitives=basis.nprimitive,
        points=points,
        tasks=limits["primitive_tile"],
        spins=plan.spin_blocks,
        sources=len(qualify_capacity.stationary_runtime_sources(plan)),
        geometry_lanes=points,
        cache_center_geometry=True,
    )
    limits["additional_device_bytes"] = (
        memory["grid_tile_peak_bytes"]
        + memory["stationary_native_integral_host_reserve_bytes"]
        + base_bytes
        + phase_bytes
        + spare
    )
    bounded, _ = qualify_capacity._method_resources(
        basis, atom_count=atoms, functional=0, spin="unpolarized", limits=limits
    )
    admitted_phase_bytes = phase_bytes if spare >= 0 else 0
    assert bounded["stationary_source_bytes"] == base_bytes + admitted_phase_bytes
    assert bounded["stationary_phased_becke_bytes"] == admitted_phase_bytes
    assert bounded["stationary_geometry_lanes"] == points
    assert bounded["stationary_center_geometry_bytes"] == 48 * pairs
    assert bounded["additional_device_peak_bound"] <= limits["additional_device_bytes"]
    assert (
        bounded["stationary_native_pair_reserve_bytes"]
        == memory["stationary_native_integral_host_reserve_bytes"]
    )


@pytest.mark.parametrize("boundary", ["minimum", "expanded"])
def test_each_row_uses_its_own_method_memory_admission(
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    original = qualify_capacity._method_resources

    def method_resources(
        basis: object,
        *,
        atom_count: int,
        functional: int,
        spin: str,
        limits: dict,
        plan: object | None = None,
    ) -> tuple[dict, object]:
        memory, plan = original(
            basis,
            atom_count=atom_count,
            functional=functional,
            spin=spin,
            limits=limits,
            plan=plan,
        )
        memory = dict(memory)
        if functional == qualify_capacity.SEMILOCAL_FUNCTIONALS["pbe"]:
            if boundary == "minimum":
                memory["minimum_additional_device_bytes"] = limits[
                    "additional_device_bytes"
                ]
            else:
                memory["additional_device_peak_bound"] = (
                    limits["additional_device_bytes"] + 1
                )
        return memory, plan

    monkeypatch.setattr(qualify_capacity, "_method_resources", method_resources)
    result = report()
    assert (
        next(case for case in result["cases"] if case["id"] == "water")["admission"][
            "outcome"
        ]
        == "blocked"
    )
    rows = {row["id"]: row for row in result["rows"]}

    assert rows["lda/rks/water/fp64_energy_forces"]["admission"]["outcome"] == (
        "passes_static_stationary_caps"
    )
    assert rows["r2scan/rks/water/fp64_energy_forces"]["admission"]["outcome"] == (
        "passes_static_stationary_caps"
    )
    pbe = rows["pbe/rks/water/fp64_energy_forces"]["admission"]
    assert pbe["outcome"] == "blocked"
    assert pbe["first_blocker"]["gate"] == "additional_device_budget"


def test_public_selector_contract_rejects_changed_semilocal_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = qualify_capacity.resolve_ks_options

    def changed(selector: str) -> SimpleNamespace:
        options = original(selector)
        return SimpleNamespace(
            coefficients=(0.5, 1.0, 0.0),
            execution_plan=options.execution_plan,
        )

    monkeypatch.setattr(qualify_capacity, "resolve_ks_options", changed)
    plan = qualify_capacity._qualified_aot_plan(1, "unpolarized")

    with pytest.raises(RuntimeError, match="semilocal coefficients"):
        qualify_capacity._public_selector_contract(
            "pbe-rks",
            expected_functional=1,
            expected_spin="unpolarized",
            stationary_plan=plan,
        )


def test_public_selector_contract_rejects_changed_hybrid_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = qualify_capacity.resolve_ks_options

    def changed(selector: str, options: object | None = None) -> SimpleNamespace:
        resolved = original(selector, options)
        return SimpleNamespace(
            coefficients=(1.0, 1.0, -0.125),
            execution_plan=resolved.execution_plan,
        )

    monkeypatch.setattr(qualify_capacity, "resolve_ks_options", changed)
    method_ir, _ = qualify_capacity.resolve_ks_method("b3lyp-rks")
    plan = qualify_capacity.StationaryGradientPlan(
        method_ir,
        qualify_capacity.StationaryMeanField(qualify_capacity.SCF_POINT_MODEL),
    )

    with pytest.raises(RuntimeError, match="scientific coefficients"):
        qualify_capacity._public_selector_contract(
            "b3lyp-rks",
            expected_functional=3,
            expected_spin="unpolarized",
            stationary_plan=plan,
            grid_spec=qualify_capacity.GridSpec(),
        )


def test_public_selector_contract_rejects_removed_native_eligibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qualify_capacity.generated_methods,
        "NATIVE_DFT_METHOD_IDS",
        qualify_capacity.generated_methods.NATIVE_DFT_METHOD_IDS - {7},
    )
    plan = qualify_capacity._qualified_aot_plan(1, "unpolarized")

    with pytest.raises(RuntimeError, match="native DFT eligibility"):
        qualify_capacity._public_selector_contract(
            "pbe-rks",
            expected_functional=1,
            expected_spin="unpolarized",
            stationary_plan=plan,
        )


def test_machine_readable_report_round_trips_without_nonfinite_values() -> None:
    result = report()
    encoded = json.dumps(result, allow_nan=False, sort_keys=True)
    assert json.loads(encoded) == result


def test_report_rejects_a_repository_other_than_its_import_checkout(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="checkout containing this tool"):
        qualify_capacity.build_report(tmp_path)


def test_public_report_binds_the_clean_git_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "e" * 40
    monkeypatch.setattr(qualify_capacity, "_clean_git_sha", lambda _, **__: revision)
    monkeypatch.setattr(qualify_capacity, "_PRELOADED_LOCAL_MODULES", frozenset())
    monkeypatch.setattr(qualify_capacity, "_DIRECT_SOURCE_EXECUTION", True)

    result = qualify_capacity.build_report(ROOT)

    assert result["source"]["sha"] == revision


def test_public_report_cannot_exempt_an_arbitrary_dirty_path() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'output_path'"):
        qualify_capacity.build_report(  # type: ignore[call-arg]
            ROOT,
            output_path=ROOT / "python/generativeqc/calculator.py",
        )


def test_source_contract_hashes_do_not_use_version_dependent_ast_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_ast_dump(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("source contracts must not depend on ast.dump formatting")

    monkeypatch.setattr(qualify_capacity.ast, "dump", reject_ast_dump)

    basis = qualify_capacity._basis_layout_contract(ROOT)
    expansion = qualify_capacity._spd_expansion_contract(ROOT)

    assert basis["native_ao_constructor_contract_sha256"] == (
        current_python_owner_identity(
            "python/generativeqc_compiler/dft/ao.py", "__init__", owner="NativeAO"
        )
    )
    assert expansion["stationary_layout_contract_sha256"] == (
        current_python_owner_identity(
            "python/generativeqc/_stationary_cuda_policies.py", "_layout"
        )
    )


def test_clean_git_sha_ignores_only_the_requested_report_output(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("config", "user.name", "Capacity Test")
    git("config", "user.email", "capacity@example.invalid")
    (repository / "tracked.json").write_text("{}\n", encoding="utf-8")
    git("add", "tracked.json")
    git("commit", "-m", "fixture")
    revision = git("rev-parse", "HEAD").stdout.strip()

    output = repository / "capacity-report.json"
    output.write_text("first run\n", encoding="utf-8")
    assert qualify_capacity._report_output_exemption(repository, output) == (
        output.resolve()
    )
    assert qualify_capacity._clean_git_sha(repository, ignored_path=output) == revision

    with pytest.raises(ValueError, match="must not replace a tracked file"):
        qualify_capacity._report_output_exemption(
            repository, repository / "tracked.json"
        )
    with pytest.raises(ValueError, match="must be a JSON file"):
        qualify_capacity._report_output_exemption(
            repository, repository / "capacity-report.py"
        )
    aot_directory = repository / "aot"
    aot_directory.mkdir()
    with pytest.raises(ValueError, match="must not overlap AOT evidence"):
        qualify_capacity._report_output_exemption(
            repository,
            aot_directory / "pbe_rks_spd.json",
            aot_directory=aot_directory,
        )

    (repository / "unrelated.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="clean Git worktree"):
        qualify_capacity._clean_git_sha(repository, ignored_path=output)


@pytest.mark.parametrize("flag", ("--assume-unchanged", "--skip-worktree"))
def test_clean_git_sha_rejects_hidden_index_paths(
    tmp_path: Path,
    flag: str,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("config", "user.name", "Capacity Test")
    git("config", "user.email", "capacity@example.invalid")
    tracked = repository / "tracked.py"
    tracked.write_text("ORIGINAL = True\n", encoding="utf-8")
    git("add", "tracked.py")
    git("commit", "-m", "fixture")
    git("update-index", flag, "tracked.py")
    tracked.write_text("ORIGINAL = False\n", encoding="utf-8")

    assert git("status", "--porcelain").stdout == ""
    with pytest.raises(
        RuntimeError,
        match="rejects assume-unchanged/skip-worktree paths: tracked.py",
    ):
        qualify_capacity._clean_git_sha(repository)


def test_report_output_rejects_hard_link_to_aot_evidence(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    aot_directory = repository / "aot"
    aot_directory.mkdir()
    evidence = aot_directory / "pbe_rks_spd.json"
    evidence.write_text('{"evidence": true}\n', encoding="utf-8")
    output_directory = tmp_path / "reports"
    output_directory.mkdir()
    output = output_directory / "capacity.json"
    os.link(evidence, output)

    with pytest.raises(ValueError, match="must not be a hard link"):
        qualify_capacity._report_output_exemption(
            repository,
            output,
            aot_directory=aot_directory,
        )

    assert evidence.read_text(encoding="utf-8") == '{"evidence": true}\n'


def test_report_output_rejects_symlinked_aot_evidence(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    aot_directory = repository / "aot"
    aot_directory.mkdir()
    external = tmp_path / "external-evidence.json"
    external.write_text('{"evidence": true}\n', encoding="utf-8")
    try:
        os.symlink(external, aot_directory / "pbe_rks_spd.json")
    except OSError as error:
        pytest.skip(f"filesystem cannot create a test symlink: {error}")

    with pytest.raises(ValueError, match="AOT evidence must not contain symlinks"):
        qualify_capacity._report_output_exemption(
            repository,
            external,
            aot_directory=aot_directory,
        )
    with pytest.raises(ValueError, match="AOT evidence must not contain symlinks"):
        report(aot_directory=aot_directory)

    assert external.read_text(encoding="utf-8") == '{"evidence": true}\n'


def test_report_rejects_symlinked_aot_directory_ancestor(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    real_parent = tmp_path / "real-aot-parent"
    aot_directory = real_parent / "package"
    aot_directory.mkdir(parents=True)
    alias_parent = tmp_path / "alias-aot-parent"
    try:
        os.symlink(real_parent, alias_parent, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"filesystem cannot create a test directory symlink: {error}")
    aliased_aot = alias_parent / "package"
    assert not aliased_aot.is_symlink()

    with pytest.raises(ValueError, match="AOT evidence must not contain symlinks"):
        report(aot_directory=aliased_aot)


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "size_add(size_add(5, size_mul(18, geometry_lanes))",
            "size_add(size_add(4, size_mul(18, geometry_lanes))",
        ),
        ("ntask > 4096", "ntask > 4097"),
    ],
)
def test_memory_bounds_fail_closed_when_native_allocation_moves(
    tmp_path: Path, old: str, new: str, required_native_cxx: "NativeCxx"
) -> None:
    source = (ROOT / "python/generativeqc/_stationary_cuda.py").read_text(
        encoding="utf-8"
    )
    stationary_contract_tree(tmp_path, source)
    target = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    native = target.read_text(encoding="utf-8")
    assert old in native
    target.write_text(native.replace(old, new, 1), encoding="utf-8")

    with pytest.raises(subprocess.CalledProcessError):
        assert_native_allocation_contract(
            target.read_text(), tmp_path, required_native_cxx
        )


def test_snapshot_basis_defaults_and_representation_guard() -> None:
    """snapshot_basis defaults named strings to cartesian and rejects conflicts."""
    cartesian = qualify_capacity.snapshot_basis("def2-svp")
    spherical = qualify_capacity.snapshot_basis("def2-svp", "spherical")
    assert cartesian.representation == "cartesian"
    assert spherical.representation == "spherical"
    assert qualify_capacity.snapshot_basis(spherical, "spherical") is spherical
    with pytest.raises(ValueError, match="representation conflicts"):
        qualify_capacity.snapshot_basis(spherical, "cartesian")


@pytest.mark.parametrize(
    ("relative", "old", "new", "message"),
    [
        (
            "python/generativeqc/basis.py",
            "for row in shell.coefficients:",
            "for row in shell.coefficients[:1]:",
            "shells_for basis lowering contract changed",
        ),
        (
            "python/generativeqc/_calculator_native.py",
            "            )\n            if isinstance(selected_basis, BasisSet)",
            "            )[:1]\n            if isinstance(selected_basis, BasisSet)",
            "_shells_for_atoms basis lowering contract changed",
        ),
        (
            "python/generativeqc/_calculator_native.py",
            "shells = self._shells_for_atoms(atoms, basis)",
            "shells = self._shells_for_atoms(atoms, basis)[:1]",
            "_create_native_system basis lowering contract changed",
        ),
    ],
)
def test_basis_counts_fail_closed_when_production_lowering_moves(
    tmp_path: Path,
    relative: str,
    old: str,
    new: str,
    message: str,
) -> None:
    copy_contract_files(
        tmp_path,
        (
            "python/generativeqc_compiler/dft/ao.py",
            "python/generativeqc/_model_resolution.py",
            "python/generativeqc/basis.py",
            "python/generativeqc/calculator.py",
            "python/generativeqc/_calculator_native.py",
        ),
    )
    target = tmp_path / relative
    source = target.read_text(encoding="utf-8")
    assert old in source
    target.write_text(source.replace(old, new, 1), encoding="utf-8")

    with pytest.raises(RuntimeError, match=message):
        qualify_capacity._basis_layout_contract(tmp_path)


@pytest.mark.parametrize(
    ("owner", "old", "new"),
    [
        (
            "_shells_for_atoms",
            "            )\n            if isinstance(selected_basis, BasisSet)",
            "            )[:1]\n            if isinstance(selected_basis, BasisSet)",
        ),
        (
            "_shells_for_atoms",
            'role="auxiliary" if auxiliary else "orbital"',
            'role="orbital"',
        ),
        ("_shells_for_atoms", "operator=selected_operator", "operator='overlap'"),
        ("_shells_for_atoms", "else self._device_name", "else 'cpu'"),
        ("_shells_for_atoms", "self._density_fitting_backend()", "self._device_name"),
        ("_basis_for_atoms", "self._representation_name)", "'cartesian')"),
        (
            "_basis_for_atoms",
            "if auxiliary else self._device_name",
            "if auxiliary else 'cpu'",
        ),
        (
            "_basis_for_atoms",
            "self._density_fitting_backend() if auxiliary",
            "self._device_name if auxiliary",
        ),
        ("_basis_for_atoms", "operator=selected_operator", "operator='overlap'"),
        (
            "_shells_for_atoms",
            "derivative_order=derivative_order",
            "derivative_order=0",
        ),
        (
            "_basis_for_atoms",
            'role="auxiliary" if auxiliary else "orbital"',
            'role="orbital"',
        ),
        (
            "_basis_for_atoms",
            "consumer=selected_consumer",
            "consumer=None",
        ),
        (
            "_basis_for_atoms",
            "_calc_mod().require_basis(",
            "(lambda *args, **kwargs: None)(",
        ),
        (
            "_create_native_system",
            "shells = self._shells_for_atoms(atoms, basis)",
            "shells = self._shells_for_atoms(atoms, basis)[:1]",
        ),
        ("_create_native_system", "shell.atom_index,", "0,"),
        ("_create_native_system", "shell.angular_momentum,", "0,"),
        (
            "_create_native_system",
            "                    offset,",
            "                    0,",
        ),
        (
            "_create_native_system",
            "flattened_primitives.extend(shell.primitives)",
            "flattened_primitives.extend(shell.primitives[:1])",
        ),
        (
            "_create_native_system",
            "p.exponent, p.coefficient",
            "p.exponent, -p.coefficient",
        ),
        ("_create_native_system", "_native.BASIS_SPHERICAL", "_native.BASIS_CARTESIAN"),
        (
            "_create_native_system",
            'checked_integer(charge, "ionic charge", low=-(2**31), high=2**31 - 1)',
            "None",
        ),
        (
            "_create_native_system",
            'checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)',
            "None",
        ),
        ("_create_native_system", "source.has_ecp", "False"),
        (
            "_create_native_system",
            "!= _native.DENSITY_FITTING_NONE",
            "== _native.DENSITY_FITTING_NONE",
        ),
        (
            "_create_native_system",
            "isinstance(selected_basis, BasisSet)",
            "False",
        ),
        (
            "_create_native_system",
            "if auxiliary_consumer:",
            "if False:",
        ),
        ("_create_native_system", "_native.check(", "(lambda *args, **kwargs: None)("),
    ],
)
def test_calculator_basis_semantics_reject_changed_admission_and_descriptors(
    tmp_path: Path, owner: str, old: str, new: str
) -> None:
    relative = "python/generativeqc/_calculator_native.py"
    copy_contract_files(tmp_path, ("python/generativeqc/calculator.py", relative))
    target = tmp_path / relative
    source = target.read_text()
    node = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == owner
    )
    segment = ast.get_source_segment(source, node)
    assert segment is not None and old in segment
    target.write_text(source.replace(segment, segment.replace(old, new), 1))
    with pytest.raises(RuntimeError, match="basis lowering contract changed"):
        qualify_capacity._calculator_basis_contract(tmp_path)


def test_calculator_basis_semantics_accept_refactors_without_native_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ctypes

    from generativeqc import _native

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("capacity contract must not load a native library")

    monkeypatch.setattr(_native, "load_library", forbidden)
    monkeypatch.setattr(ctypes, "CDLL", forbidden)
    relative = "python/generativeqc/_calculator_native.py"
    copy_contract_files(tmp_path, ("python/generativeqc/calculator.py", relative))
    original = qualify_capacity._calculator_basis_contract(tmp_path)
    target = tmp_path / relative
    source = target.read_text()
    forwarding = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "selected_basis"
        and node.func.attr == "shells_for"
    )
    call = ast.get_source_segment(source, forwarding)
    assert call is not None
    source = source.replace(call, f"tuple({call})", 1).replace(
        "shells = self._shells_for_atoms(atoms, basis)",
        "shells = tuple(self._shells_for_atoms(atoms, basis))",
        1,
    )
    target.write_text(source)
    observed = qualify_capacity._calculator_basis_contract(tmp_path)
    assert observed[0] != original[0]
    assert observed[1] != original[1]


@pytest.mark.parametrize(
    "old,new",
    [
        ("for row in shell.coefficients:", "for row in shell.coefficients[:1]:"),
        ("Primitive(float(e), float(c))", "Primitive(float(e), -float(c))"),
        ("                            index,", "                            0,"),
        ("role=role", 'role="orbital"'),
        ("consumer=consumer", "consumer=None"),
        ("derivative_order=derivative_order", "derivative_order=0"),
        ("backend=backend", 'backend="cpu"'),
        ("operator=operator", 'operator="eri"'),
        ("        require_basis(", "        (lambda *args, **kwargs: None)("),
    ],
)
def test_basis_shell_expansion_rejects_census_and_admission_mutations(
    tmp_path: Path, old: str, new: str
) -> None:
    relative = "python/generativeqc/basis.py"
    copy_contract_files(tmp_path, (relative,))
    target = tmp_path / relative
    source = target.read_text()
    assert old in source
    target.write_text(source.replace(old, new, 1))
    with pytest.raises(
        RuntimeError, match="shells_for basis lowering contract changed"
    ):
        qualify_capacity._basis_shell_expansion_contract(tmp_path)


def test_basis_shell_expansion_provenance_accepts_equivalent_refactoring(
    tmp_path: Path,
) -> None:
    relative = "python/generativeqc/basis.py"
    copy_contract_files(tmp_path, (relative,))
    before = qualify_capacity._basis_shell_expansion_contract(tmp_path)
    target = tmp_path / relative
    source = target.read_text()
    source = (
        source.replace("result = []", "expanded_shells = []")
        .replace("result.append(", "expanded_shells.append(")
        .replace("return tuple(result)", "return tuple(expanded_shells)")
    )
    target.write_text(source)
    assert qualify_capacity._basis_shell_expansion_contract(tmp_path) != before


def test_public_selector_contract_rejects_changed_functional_lowering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qualify_capacity, "native_xc_functional_code", lambda _: 0)
    plan = qualify_capacity._qualified_aot_plan(1, "unpolarized")

    with pytest.raises(RuntimeError, match="native functional-family lowering"):
        qualify_capacity._public_selector_contract(
            "pbe-rks",
            expected_functional=1,
            expected_spin="unpolarized",
            stationary_plan=plan,
        )


def test_package_inventory_records_refactors_without_claiming_binary_qualification(
    tmp_path: Path,
) -> None:
    """CMake source identity changes must not invalidate a source-only census."""
    target = tmp_path / "cmake"
    target.mkdir()
    for name in ("GenerativeQCCuda.cmake", "GenerativeQCStationaryProfiles.cmake"):
        (target / name).write_text(
            (ROOT / "cmake" / name).read_text(), encoding="utf-8"
        )
    before = qualify_capacity._source_package_inventory(tmp_path)
    policy = target / "GenerativeQCStationaryProfiles.cmake"
    policy.write_text(policy.read_text() + "\n# A declaration-preserving refactor.\n")
    after = qualify_capacity._source_package_inventory(tmp_path)
    assert after["profiles"] == before["profiles"]
    assert after["component_domain"] == before["component_domain"]
    assert after["cmake_contract_sha256"] != before["cmake_contract_sha256"]


def assert_native_spd_expansion_contract(
    repository: Path, tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Check actual native s/p/d output against independently stated AO tables."""
    harness = tmp_path / "spd_expansion.cpp"
    harness.write_text(
        r"""
#include <iomanip>
#include <iostream>
#include "molecule/basis.hpp"
int main() {
  using namespace generativeqc;
  std::cout << std::setprecision(17);
  for (const auto representation : {GENERATIVEQC_BASIS_CARTESIAN,
                                    GENERATIVEQC_BASIS_SPHERICAL}) {
    for (unsigned l = 0; l <= 2; ++l) {
      const auto expansions = molecule::ao_expansions(l, representation);
      std::cout << expansions.size() << '\n';
      for (const auto& ao : expansions) {
        std::cout << ao.size() << '\n';
        for (const auto& term : ao)
          std::cout << term.component[0] << ' ' << term.component[1] << ' '
                    << term.component[2] << ' ' << term.coefficient << '\n';
      }
    }
  }
}
""",
        encoding="utf-8",
    )
    executable = native_cxx.build_executable(
        [harness, repository / "src/molecule/basis.cpp"],
        tmp_path / "spd_expansion",
        compile_args=(
            "-std=c++20",
            "-O0",
            f"-I{repository / 'src'}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ),
    )
    output = iter(
        subprocess.run(
            [str(executable)], check=True, capture_output=True, text=True, timeout=30
        ).stdout.splitlines()
    )
    cartesian = (
        (((0, 0, 0, 1.0),),),
        (((1, 0, 0, 1.0),), ((0, 1, 0, 1.0),), ((0, 0, 1, 1.0),)),
        (
            ((2, 0, 0, 1.0),),
            ((1, 1, 0, 1.0),),
            ((1, 0, 1, 1.0),),
            ((0, 2, 0, 1.0),),
            ((0, 1, 1, 1.0),),
            ((0, 0, 2, 1.0),),
        ),
    )
    root_three_over_two = 3.0**0.5 / 2.0
    spherical_d = (
        ((1, 1, 0, 1.0),),
        ((0, 1, 1, 1.0),),
        ((2, 0, 0, -0.5), (0, 2, 0, -0.5), (0, 0, 2, 1.0)),
        ((1, 0, 1, 1.0),),
        ((2, 0, 0, root_three_over_two), (0, 2, 0, -root_three_over_two)),
    )
    spherical = (*cartesian[:2], spherical_d)
    try:
        for expansions in (*cartesian, *spherical):
            assert int(next(output)) == len(expansions)
            for expected_ao in expansions:
                assert int(next(output)) == len(expected_ao)
                for expected_term in expected_ao:
                    actual = tuple(map(float, next(output).split()))
                    assert actual[:3] == expected_term[:3]
                    assert actual[3] == pytest.approx(
                        expected_term[3], abs=1e-15, rel=1e-15
                    )
        assert next(output, None) is None
        assert {l: sum(map(len, aos)) for l, aos in enumerate(spherical)} == (
            qualify_capacity.SPARSE_SPHERICAL_COMPONENT_TERMS
        )
    except (AssertionError, StopIteration, ValueError) as error:
        raise AssertionError("native s/p/d expansion contract changed") from error


def test_spherical_component_counts_match_actual_native_expansions(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    assert_native_spd_expansion_contract(ROOT, tmp_path, required_native_cxx)


@pytest.mark.parametrize(
    "old,new",
    [
        (", {{0, 2, 0}, -root_three_over_two}", ""),
        (
            "components.push_back({static_cast<unsigned>(lx), ly, lz});",
            "components.push_back({0, ly, lz});",
        ),
        ("{{0, 0, 2}, 1.0}", "{{0, 0, 2}, -1.0}"),
    ],
)
def test_spherical_component_count_rejects_native_expansion_regressions(
    tmp_path: Path, required_native_cxx: "NativeCxx", old: str, new: str
) -> None:
    spd_contract_tree(tmp_path)
    target = tmp_path / "src/molecule/basis.cpp"
    source = target.read_text()
    assert old in source
    target.write_text(source.replace(old, new, 1))
    with pytest.raises(AssertionError, match="s/p/d expansion contract changed"):
        assert_native_spd_expansion_contract(tmp_path, tmp_path, required_native_cxx)


def test_spherical_component_provenance_accepts_native_refactoring(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    spd_contract_tree(tmp_path)
    before = qualify_capacity._spd_expansion_contract(tmp_path)
    target = tmp_path / "src/molecule/basis.cpp"
    source = target.read_text()
    target.write_text(source.replace("root_three_over_two", "sqrt_three_halved"))
    after = qualify_capacity._spd_expansion_contract(tmp_path)
    assert (
        after["spd_expansion_contract_sha256"]
        != before["spd_expansion_contract_sha256"]
    )
    assert (
        after["sparse_spherical_component_terms"]
        == before["sparse_spherical_component_terms"]
    )
    assert_native_spd_expansion_contract(tmp_path, tmp_path, required_native_cxx)


def test_native_shell_ao_count_and_cartesian_count_contract(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    """Compile and execute native shell_ao_count, cartesian_count and ao_count."""
    harness = tmp_path / "ao_count_contract.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cstddef>
#include <limits>
#include "molecule/basis.hpp"
int main() {
  using namespace generativeqc;
  for (unsigned l = 0; l <= 6; ++l) {
    const std::size_t expected_cart = static_cast<std::size_t>((l + 1) * (l + 2) / 2);
    const std::size_t expected_sph = static_cast<std::size_t>(2 * l + 1);
    assert(molecule::cartesian_count(l) == expected_cart);
    assert(molecule::shell_ao_count(l, GENERATIVEQC_BASIS_CARTESIAN) == expected_cart);
    assert(molecule::shell_ao_count(l, GENERATIVEQC_BASIS_SPHERICAL) == expected_sph);
  }
  core::System spherical{};
  spherical.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  spherical.shells = {{0, 0, {}}, {0, 1, {}}, {0, 2, {}}, {0, 3, {}}};
  assert(molecule::ao_count(spherical) == 1 + 3 + 5 + 7);
  assert(molecule::cartesian_ao_count(spherical) == 1 + 3 + 6 + 10);

  core::System cartesian = spherical;
  cartesian.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  assert(molecule::ao_count(cartesian) == 1 + 3 + 6 + 10);
  return 0;
}
""",
        encoding="utf-8",
    )
    executable = required_native_cxx.build_executable(
        [harness, ROOT / "src/molecule/basis.cpp"],
        tmp_path / "ao_count_contract",
        compile_args=(
            "-std=c++20",
            "-O0",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=30)


def test_stationary_layout_unpacks_spherical_spd_expansions_and_guards_f_shells() -> (
    None
):
    """Execute _stationary_cuda_policies._layout on packed s/p/d AO records directly."""
    import numpy as np
    from generativeqc import _stationary_cuda_policies as runtime

    # Pack 1 atom (3 doubles), 2 primitives (4 doubles), 2 AOs (32 doubles):
    # AO 0: s shell (1 term), AO 1: spherical dz2 (3 Cartesian terms).
    packed = np.zeros(3 + 4 + 32, dtype=np.float64)
    packed[3:7] = [1.5, 0.5, 0.4, 0.8]
    ao0 = packed[7:23]
    ao0[0:4] = [0.0, 0.0, 1.0, 1.0]  # atom=0, prim_offset=0, nprim=1, nterms=1
    ao0[4:8] = [0.0, 0.0, 0.0, 1.0]  # (0,0,0), coeff=1.0
    ao1 = packed[23:39]
    ao1[0:4] = [0.0, 1.0, 1.0, 3.0]  # atom=0, prim_offset=1, nprim=1, nterms=3
    ao1[4:8] = [2.0, 0.0, 0.0, -0.5]
    ao1[8:12] = [0.0, 2.0, 0.0, -0.5]
    ao1[12:16] = [0.0, 0.0, 2.0, 1.0]

    spd_basis = SimpleNamespace(
        natom=1,
        nprimitive=2,
        packed=packed,
        shells=(
            SimpleNamespace(angular_momentum=0),
            SimpleNamespace(angular_momentum=2),
        ),
    )
    primitives, aos, expansions, requests = runtime._layout(
        spd_basis, integral_derivatives=True
    )
    assert primitives.shape == (2, 2)
    assert aos.shape == (2, 16)
    assert expansions == (
        (("", 1.0),),
        (("xx", -0.5), ("yy", -0.5), ("zz", 1.0)),
    )
    assert requests

    f_basis = SimpleNamespace(
        natom=1,
        nprimitive=2,
        packed=packed,
        shells=(SimpleNamespace(angular_momentum=3),),
    )
    with pytest.raises(NotImplementedError, match="s/p/d bases only"):
        runtime._layout(f_basis, integral_derivatives=True)
    _, _, _, geom_requests = runtime._layout(f_basis, integral_derivatives=False)
    assert geom_requests == (("nuclear", ()),)

    g_basis = SimpleNamespace(
        natom=1,
        nprimitive=2,
        packed=packed,
        shells=(SimpleNamespace(angular_momentum=4),),
    )
    with pytest.raises(NotImplementedError, match="through f bases only"):
        runtime._layout(g_basis, integral_derivatives=False)


def test_spherical_ao_count_contract_tracks_shared_native_owners(
    tmp_path: Path,
) -> None:
    spd_contract_tree(tmp_path)
    result = qualify_capacity._spd_expansion_contract(tmp_path)
    basis_cpp = (ROOT / "src/molecule/basis.cpp").read_text()
    basis_hpp = (ROOT / "src/molecule/basis.hpp").read_text()
    assert result["native_spherical_ao_count_contract_sha256"] == (
        qualify_capacity._source_span_sha256(
            basis_cpp,
            begin="std::size_t ao_count(",
            end="std::size_t cartesian_ao_count(",
            label="native spherical AO count",
        )
    )
    assert result["native_shell_ao_count_contract_sha256"] == (
        qualify_capacity._cpp_block_sha256(
            basis_hpp, "[[nodiscard]] constexpr std::size_t shell_ao_count("
        )
    )
    assert result["native_cartesian_shell_count_contract_sha256"] == (
        qualify_capacity._cpp_block_sha256(
            basis_hpp, "[[nodiscard]] constexpr std::size_t cartesian_count("
        )
    )


@pytest.mark.parametrize("owner", ["shell_ao_count", "cartesian_count"])
def test_spherical_ao_count_fails_closed_when_shared_shell_owner_is_missing(
    tmp_path: Path, owner: str
) -> None:
    spd_contract_tree(tmp_path)
    qualify_capacity._spd_expansion_contract(tmp_path)
    target = tmp_path / "src/molecule/basis.hpp"
    source = target.read_text(encoding="utf-8")
    old = f"[[nodiscard]] constexpr std::size_t {owner}("
    assert old in source
    target.write_text(source.replace(old, old.replace(owner, "missing"), 1))

    with pytest.raises(RuntimeError, match="native source block is missing"):
        qualify_capacity._spd_expansion_contract(tmp_path)


def test_force_promotion_reports_provenance_and_checks_published_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import test_dft_mp_v1_hybrid_route as route

    copy_contract_files(tmp_path, PUBLIC_ROUTE_FILES)
    before = qualify_capacity._source_public_route(tmp_path)
    monkeypatch.setattr(route, "ROOT", tmp_path)
    assert route._promoted(precision=route._native.PRECISION_FP64, method="PBE0")
    target = tmp_path / "python/generativeqc/_calculator_execution.py"
    source = target.read_text(encoding="utf-8")
    old = "and self._method in _method_manifest.NATIVE_DFT_METHOD_IDS"
    assert old in source
    target.write_text(source.replace(old, "and False", 1), encoding="utf-8")

    after = qualify_capacity._source_public_route(tmp_path)
    assert before.pop("force_capability_promotion_sha256") != after.pop(
        "force_capability_promotion_sha256"
    )
    assert before == after
    assert not route._promoted(precision=route._native.PRECISION_FP64, method="PBE0")


def test_prepared_aot_route_fails_closed_when_selection_moves(
    tmp_path: Path,
) -> None:
    relative = "python/generativeqc/_stationary_cuda_prepared.py"
    copy_contract_files(
        tmp_path, (relative, "python/generativeqc/_stationary_cuda_planning.py")
    )
    target = tmp_path / relative
    source = target.read_text(encoding="utf-8")
    old = "if aot_directory is None or ecp"
    assert old in source
    target.write_text(source.replace(old, "if True", 1), encoding="utf-8")

    with pytest.raises(RuntimeError, match="AOT selection contract changed"):
        qualify_capacity._prepared_aot_route_contract(tmp_path)


def test_prepared_aot_route_accepts_equivalent_selection(
    tmp_path: Path,
) -> None:
    """Provenance changes without invalidating equivalent backend behavior."""
    relative = "python/generativeqc/_stationary_cuda_prepared.py"
    copy_contract_files(
        tmp_path, (relative, "python/generativeqc/_stationary_cuda_planning.py")
    )
    before = qualify_capacity._prepared_aot_route_contract(tmp_path)
    path = tmp_path / relative
    source = path.read_text()
    old = "if aot_directory is None or ecp"
    assert old in source
    path.write_text(source.replace(old, "if ecp or aot_directory is None", 1))
    assert qualify_capacity._prepared_aot_route_contract(tmp_path) != before


@pytest.mark.parametrize(
    "old,new",
    [
        ("if native_grid_library is None\n", "if True\n"),
        ("if device_peak_bound > max_device_bytes:", "if False:"),
        ("if retained_host > max_host_bytes:", "if False:"),
    ],
)
def test_prepared_aot_route_checks_grid_fallback_and_early_budgets(
    tmp_path: Path,
    old: str,
    new: str,
) -> None:
    """Execute invalid routing and capacity policies against inert boundaries."""
    relative = "python/generativeqc/_stationary_cuda_prepared.py"
    copy_contract_files(
        tmp_path, (relative, "python/generativeqc/_stationary_cuda_planning.py")
    )
    qualify_capacity._prepared_aot_route_contract(tmp_path)
    path = tmp_path / relative
    source = path.read_text()
    assert old in source
    offset = source.index(old, source.index("    def ensure("))
    path.write_text(source[:offset] + source[offset:].replace(old, new, 1))
    with pytest.raises(RuntimeError, match="AOT selection contract changed"):
        qualify_capacity._prepared_aot_route_contract(tmp_path)


@pytest.mark.parametrize(
    "field,replacement",
    [("resident_ao_cutoff", "None"), ("resident_ao_cache_bytes", "0")],
)
def test_prepared_request_cannot_drop_the_resident_ao_policy(
    tmp_path: Path, field: str, replacement: str
) -> None:
    relative = "python/generativeqc/_stationary_cuda_prepared.py"
    copy_contract_files(
        tmp_path, (relative, "python/generativeqc/_stationary_cuda_planning.py")
    )
    qualify_capacity._prepared_aot_route_contract(tmp_path)
    target = tmp_path / relative
    source = target.read_text(encoding="utf-8")
    old = f'"{field}": {field},'
    assert old in source
    target.write_text(
        source.replace(old, f'"{field}": {replacement},', 1), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="AO request contract changed"):
        qualify_capacity._prepared_aot_route_contract(tmp_path)


def test_prepared_request_cannot_drop_the_restricted_point_policy(
    tmp_path: Path,
) -> None:
    relative = "python/generativeqc/_stationary_cuda_prepared.py"
    copy_contract_files(
        tmp_path, (relative, "python/generativeqc/_stationary_cuda_planning.py")
    )
    qualify_capacity._prepared_aot_route_contract(tmp_path)
    target = tmp_path / relative
    source = target.read_text(encoding="utf-8")
    old = '"pbe0_restricted_point": _resolve_restricted_point_policy(),'
    assert source.count(old) == 1
    target.write_text(
        source.replace(old, '"pbe0_restricted_point": True,', 1), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="AO request contract changed"):
        qualify_capacity._prepared_aot_route_contract(tmp_path)


@pytest.mark.parametrize(
    "method,old,new,gate",
    [
        (
            "_request",
            '"fp32_semilocal_geometry": fp32_semilocal_geometry,',
            '"fp32_semilocal_geometry": False,',
            "AO request",
        ),
        (
            "ensure",
            "fp32_semilocal_geometry=fp32_semilocal_geometry,",
            "fp32_semilocal_geometry=False,",
            "AOT selection",
        ),
        (
            "ensure",
            "fp32_geometry=fp32_semilocal_geometry,",
            "fp32_geometry=False,",
            "AOT selection",
        ),
    ],
)
def test_prepared_precision_mode_binds_replay_identity_and_source_owner(
    tmp_path: Path, method: str, old: str, new: str, gate: str
) -> None:
    relative = "python/generativeqc/_stationary_cuda_prepared.py"
    copy_contract_files(
        tmp_path, (relative, "python/generativeqc/_stationary_cuda_planning.py")
    )
    path = tmp_path / relative
    source = path.read_text()
    owner = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef)
        and node.name == "PreparedStationaryCudaExecution"
    )
    method_node = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == method
    )
    segment = ast.get_source_segment(source, method_node)
    assert segment is not None and old in segment
    path.write_text(source.replace(segment, segment.replace(old, new, 1), 1))
    with pytest.raises(RuntimeError, match=f"{gate} contract changed"):
        qualify_capacity._prepared_aot_route_contract(tmp_path)


@pytest.mark.parametrize(
    "relative,marker,addition,key",
    (
        (
            "python/generativeqc_compiler/dft/grid.py",
            "        atoms = owned_atoms(self.atoms)",
            "\n        # Harmless grid-owner provenance change.",
            "source_only_molecular_grid_sha256",
        ),
        (
            "python/generativeqc_compiler/xc/quadrature_cuda.py",
            "  Layout l{};",
            "\n  // Harmless layout-owner provenance change.",
            "generated_quadrature_layout_sha256",
        ),
        (
            "src/dft/cuda_quadrature.cu",
            "MolecularGrid MolecularGrid::from_cuda(",
            "/* Harmless CUDA-owner provenance change. */",
            "native_cuda_grid_sha256",
        ),
    ),
)
def test_grid_implementation_changes_are_recorded_as_provenance(
    tmp_path: Path, relative: str, marker: str, addition: str, key: str
) -> None:
    """Actual point/layout execution is tested separately from source provenance."""
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    before = qualify_capacity._grid_count_contract(tmp_path)
    target = tmp_path / relative
    source = target.read_text(encoding="utf-8")
    assert source.count(marker) == 1
    target.write_text(source.replace(marker, marker + addition, 1), encoding="utf-8")
    after = qualify_capacity._grid_count_contract(tmp_path)
    assert before[key] != after[key]
    assert before["point_count_definition"] == after["point_count_definition"]


@pytest.mark.parametrize(
    "anchor",
    ["dft::MolecularGrid ks_molecular_grid(", "class KsPreparedCalculation"],
)
def test_grid_count_ignores_adjacent_native_helpers(
    tmp_path: Path, anchor: str
) -> None:
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    expected = qualify_capacity._grid_count_contract(tmp_path)
    target = tmp_path / "src/methods/dft_method.cpp"
    source = target.read_text(encoding="utf-8")
    assert source.count(anchor) == 1
    helper = "void unrelated_preparation_helper() { if (true) { return; } }\n\n"
    target.write_text(source.replace(anchor, helper + anchor, 1), encoding="utf-8")

    assert qualify_capacity._grid_count_contract(tmp_path) == expected


def test_grid_count_fails_closed_when_public_abi_lowering_moves(
    tmp_path: Path,
) -> None:
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    target = tmp_path / "python/generativeqc/ks.py"
    source = target.read_text(encoding="utf-8")
    old = "        grid.radial_points,"
    assert old in source
    target.write_text(
        source.replace(old, "        grid.radial_points + 1,", 1),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="grid point-count contract changed"):
        qualify_capacity._grid_count_contract(tmp_path)


def test_grid_abi_provenance_tracks_harmless_lowerer_edits(tmp_path: Path) -> None:
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    before = qualify_capacity._grid_count_contract(tmp_path)
    target = tmp_path / "python/generativeqc/ks.py"
    source = target.read_text()
    position = source.index(
        "    grid = options.grid", source.index("def native_ks_options(")
    )
    target.write_text(
        source[:position]
        + "    # Harmless source-only formatting change.\n"
        + source[position:]
    )
    after = qualify_capacity._grid_count_contract(tmp_path)
    assert after["public_grid_abi_sha256"] != before["public_grid_abi_sha256"]
    assert after["point_count_definition"] == before["point_count_definition"]


def test_native_execution_provenance_tracks_harmless_body_edits(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    stationary_contract_tree(
        tmp_path, (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    )
    before = qualify_capacity._source_limits(tmp_path)["primitive_page_contract_sha256"]
    target = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    source = target.read_text()
    labels = {
        "native_reset_sha256": "int stationary_reset(",
        "native_geometry_reset_sha256": "int stationary_geometry_reset(",
        "native_launch_geometry_sha256": "void launch_geometry(",
        "native_phased_becke_allocation_sha256": "size_t phased_allocation(",
        "native_phased_becke_admission_sha256": "int stationary_configure_phased_becke_v1(",
    }
    for marker in labels.values():
        position = source.index("{", source.index(marker)) + 1
        source = (
            source[:position]
            + "\n// Harmless source-only formatting change.\n"
            + source[position:]
        )
    target.write_text(source)
    after = qualify_capacity._source_limits(tmp_path)["primitive_page_contract_sha256"]
    assert all(after[label] != before[label] for label in labels)
    assert_reset_contract(source, tmp_path, native_cxx)
    assert_dispatch_contract(source, tmp_path, native_cxx)


def assert_native_grid_abi(
    repository: Path, tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Execute current readers with real ABI/GridSpec declarations, without a DSO."""
    preparation = (repository / "src/methods/dft_method_preparation.cpp").read_text()
    reader = preparation[
        preparation.index("dft::GridSpec ks_grid_options(") : preparation.index(
            "void validate_ks_spin_state("
        )
    ]
    start = preparation.index(
        "    if (ks_input->struct_size < sizeof(generativeqc_ks_options)"
    )
    admission = preparation[
        start : preparation.index("    if ((ks_input->spin_channels", start)
    ]
    grid = (ROOT / "src/dft/grid.cpp").read_text()
    validator = grid[
        grid.index("void validate_grid_spec(") : grid.index(
            "std::vector<std::pair<std::size_t, std::size_t>> grid_angular_shells"
        )
    ]
    from generativeqc_compiler.xc.atomic_grid_native import emit_atomic_grid_header
    from test_stationary_task_work_budget import _block

    (tmp_path / "generated_atomic_grid.hpp").write_text(emit_atomic_grid_header())
    default_grid = _block(grid, "GridSpec default_grid_spec(")
    source = tmp_path / "grid_abi.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <climits>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include "generativeqc/generativeqc.h"
#include "dft/application_precision.hpp"
#include "dft/grid.hpp"
#include "scf/types.hpp"
#include "generated_atomic_grid.hpp"
namespace dft=generativeqc::dft;
namespace scf=generativeqc::scf;
struct MethodError:std::runtime_error { int status; MethodError(int s,const char* m):std::runtime_error(m),status(s){} };
struct NativeKsExecutionPlan { bool nonlocal_correlation=true; };
const char* expected_scf_domain(const NativeKsExecutionPlan&) { return "current-domain"; }
auto checked_precision_mode(const generativeqc_method_descriptor& d) { return d.precision_mode; }
"""
        + "\nnamespace generativeqc::dft {\n"
        + validator
        + default_grid
        + "\n}\n"
        + reader
        + r"""
bool admit(const generativeqc_method_descriptor& descriptor, scf::ScfOptions& options,
           generativeqc_backend backend = GENERATIVEQC_BACKEND_CPU_REFERENCE) {
 const auto* ks_input=descriptor.ks_options;
 bool cosx_v1=false;
"""
        + admission
        + "return cosx_v1; }\n"
        + r"""
int main() {
 static_assert(sizeof(generativeqc_ks_options)==168);
 static_assert(sizeof(generativeqc_ks_precision_options)==192);
 static_assert(sizeof(generativeqc_ks_nonlocal_grid_options)==208);
 static_assert(offsetof(generativeqc_ks_nonlocal_grid_options,grid)==200);
 generativeqc_ks_options primary{};
 primary.struct_size=sizeof(primary); primary.abi_version=GENERATIVEQC_ABI_VERSION;
 primary.scf_domain="current-domain"; primary.tile_points=37;
 primary.grid_version=1;primary.radial_points=8;primary.angular_polar=4;primary.angular_azimuth=8;
 primary.partition_iterations=3;primary.coincident_tolerance=1e-12;
 primary.xc_execution_schedule=GENERATIVEQC_XC_EXECUTION_HOST_UNFUSED;
 generativeqc_method_descriptor descriptor{};descriptor.ks_options=&primary;descriptor.precision_mode=GENERATIVEQC_PRECISION_AUTO;
 NativeKsExecutionPlan plan;
 auto read=[&](const generativeqc_ks_options* input) {
  descriptor.ks_options=input;
  scf::ScfOptions options;
  assert(!admit(descriptor,options,GENERATIVEQC_BACKEND_CPU_REFERENCE));
  return std::make_pair(ks_grid_options(descriptor,options,plan),options);
 };
 const auto legacy=read(&primary);
 assert(legacy.first.radial_points==8 && legacy.second.xc_tile_points==37);
 assert(!legacy.second.automatic_xc_tile_points);
 auto automatic_tile=primary; automatic_tile.tile_points=0;
 const auto automatic_options=read(&automatic_tile);
 assert(automatic_options.second.automatic_xc_tile_points);
 assert(automatic_options.second.xc_tile_points==256);
 auto force=primary; force.force_tile_points=8192;
 const auto force_options=read(&force);
 assert(force_options.first==legacy.first && force_options.second.xc_tile_points==37);
 assert(force_options.second.xc_force_tile_points==8192);
 force.force_tile_points=std::uint64_t{1}<<31;
 bool invalid_force=false; try {read(&force);}catch(const std::invalid_argument&){invalid_force=true;}
 assert(invalid_force);
 assert((legacy.first.element_radii==std::array<double,119>{}));
 descriptor.ks_options=nullptr;scf::ScfOptions default_options;
 const auto automatic=ks_grid_options(descriptor,default_options,plan);
 assert(default_options.automatic_xc_tile_points && default_options.xc_tile_points==256);
 assert(automatic.version==4 && automatic.radial_points==3 && automatic.angular_polar==0 && automatic.angular_azimuth==0);
 for(unsigned z=1;z<std::size(generativeqc::generated::atomic_grid::xi);++z)
   assert(automatic.element_radii[z]==generativeqc::generated::atomic_grid::bragg[z]);
 for(unsigned level:{0u,3u,9u}) {
   auto modern=primary;modern.grid_version=4;modern.radial_points=level;
   modern.angular_polar=modern.angular_azimuth=0;
   const auto current=read(&modern);
   assert(current.first.version==4 && current.first.radial_points==level);
   assert(current.first.element_radii==automatic.element_radii);
   assert(current.second.xc_tile_points==37);
 }
 for(unsigned version:{2u,3u}) {
   auto explicit_legacy=primary;explicit_legacy.grid_version=version;
   assert((read(&explicit_legacy).first.element_radii==std::array<double,119>{}));
 }
 assert(legacy.second.xc_execution_schedule==scf::ScfOptions::XcExecutionSchedule::HostUnfused);
 generativeqc_ks_precision_options precision{primary,1e-6,1e-5,3e-6};precision.base.struct_size=sizeof(precision);
 const auto old_precision=read(&precision.base);
 assert(old_precision.first==legacy.first);
 assert((old_precision.second.application_precision_budget==std::array<double,3>{1e-6,1e-5,3e-6}));
 auto secondary=primary;secondary.radial_points=4;secondary.angular_polar=8;secondary.partition_iterations=2;
 std::array<double,119> radii;radii.fill(1.0);radii[1]=1.3;secondary.element_radii=radii.data();secondary.element_radius_count=119;
 generativeqc_ks_nonlocal_grid_options independent{};independent.version=1;independent.base.base=primary;independent.base.base.struct_size=sizeof(independent);independent.grid=&secondary;
 const auto split=read(&independent.base.base);
 assert(split.first==legacy.first && split.second.nonlocal_grid_spec);
 assert(split.second.nonlocal_grid_spec->radial_points==4 && split.second.nonlocal_grid_spec->angular_polar==8);
 assert(split.second.nonlocal_grid_spec->partition_iterations==2 && split.second.nonlocal_grid_spec->element_radii[1]==1.3);
 assert(split.second.xc_tile_points==37);
 radii[1]=9;assert(split.second.nonlocal_grid_spec->element_radii[1]==1.3);
 auto modern=primary;modern.grid_version=4;modern.radial_points=3;modern.angular_polar=modern.angular_azimuth=0;
 std::array<double,119> modern_radii;modern_radii.fill(1.0);modern_radii[8]=1.7;
 modern.element_radii=modern_radii.data();modern.element_radius_count=119;
 const auto modern_copy=read(&modern);modern_radii[8]=9;
 assert(modern_copy.first.element_radii[1]==1.0 && modern_copy.first.element_radii[8]==1.7);
 auto equal=primary;std::array<double,119> units;units.fill(1);equal.element_radii=units.data();equal.element_radius_count=119;independent.grid=&equal;
 assert(!read(&independent.base.base).second.nonlocal_grid_spec);
 generativeqc_ks_cpu_ao_cache_options capacity{};
 capacity.base.base.base=primary;capacity.base.base.base.struct_size=sizeof(capacity);
 capacity.ao_cache_bytes=4096;
 const auto cached=read(&capacity.base.base.base);
 assert(cached.first==legacy.first && !cached.second.nonlocal_grid_spec);
 assert(cached.second.cpu_rks_ao_cache_bytes==capacity.ao_cache_bytes);
 unsigned rejected=0;
 for(auto size:std::array<std::size_t,8>{0,167,169,191,193,207,209,sizeof(capacity)+1}) {
  // Keep backing storage for every known layout when a mutation bypasses size admission.
  auto bad=capacity;bad.base.base.base.struct_size=size;
  try {read(&bad.base.base.base);}catch(const MethodError& e){assert(e.status==GENERATIVEQC_STATUS_ABI_MISMATCH);++rejected;}
 }
 for(unsigned mode=0;mode<11;++mode) {
  auto bad=independent;auto inner=secondary;bad.grid=&inner;
  if(mode==0)bad.version=0;
  if(mode==1)bad.version=2;
  if(mode==2)bad.reserved=1;
  if(mode==3)bad.grid=nullptr;
  if(mode==4)inner.struct_size=sizeof(generativeqc_ks_precision_options);
  if(mode==5)inner.abi_version=GENERATIVEQC_ABI_VERSION+1;
  if(mode==6)inner.scf_domain="wrong";
  if(mode==7)inner.radial_points=0;
  if(mode==8)inner.tile_points=static_cast<std::uint64_t>(INT_MAX)+1;
  if(mode==9)inner.element_radius_count=118;
  if(mode==10)plan.nonlocal_correlation=false;
  try {read(&bad.base.base);}catch(const std::exception&){++rejected;}
  plan.nonlocal_correlation=true;
 }
 assert(rejected==19);
 generativeqc_ks_exchange_provider_options exchange{primary,GENERATIVEQC_KS_EXCHANGE_PROVIDER_DEFAULT,0};
 exchange.base.struct_size=sizeof(exchange);descriptor.ks_options=&exchange.base;
 scf::ScfOptions exchange_options;
 assert(!admit(descriptor,exchange_options));
 exchange.exchange_provider=GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1;
 assert(admit(descriptor,exchange_options));
 exchange.reserved=1;
 try {admit(descriptor,exchange_options);assert(false);}catch(const MethodError& e){assert(e.status==GENERATIVEQC_STATUS_INVALID_ARGUMENT);}
 exchange.reserved=0;exchange.exchange_provider=99;
 try {admit(descriptor,exchange_options);assert(false);}catch(const MethodError& e){assert(e.status==GENERATIVEQC_STATUS_INVALID_ARGUMENT);}
 precision.energy=-1;try {read(&precision.base);assert(false);}catch(const MethodError& e){assert(e.status==GENERATIVEQC_STATUS_INVALID_ARGUMENT);}
 std::cout<<"PASS real-header legacy168/192/private208, automatic and explicit tiles, copied prescription, normalized equality, 19 invalid/unsupported controls, negative precision budget\n";
}
"""
    )
    binary = tmp_path / "grid_abi"
    native_cxx.build_executable(
        [source],
        binary,
        compile_args=[
            "-std=c++20",
            "-O0",
            f"-I{repository / 'include'}",
            f"-I{repository / 'src'}",
            f"-I{ROOT / 'include'}",
            f"-I{ROOT / 'src'}",
        ],
    )
    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, check=False, timeout=10
    )
    assert result.returncode == 0, (
        "native grid ABI contract changed: " + result.stdout + result.stderr
    )


def test_native_grid_abi_preserves_legacy_and_private_layouts(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    assert_native_grid_abi(ROOT, tmp_path, required_native_cxx)


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "grid.radial_points = input.radial_points;",
            "grid.radial_points = input.radial_points + 1;",
        ),
        (
            "options.xc_tile_points = input.tile_points ? input.tile_points : 256;",
            "options.xc_tile_points = input.tile_points + 1;",
        ),
        (
            "if (ks_input->struct_size != sizeof(generativeqc_ks_options) &&",
            "if (false && ks_input->struct_size != sizeof(generativeqc_ks_options) &&",
        ),
        ("if (!execution_plan.nonlocal_correlation)", "if (false)"),
        (
            "if (descriptor.ks_options->grid_version != 4) grid = dft::GridSpec{};",
            "if (false) grid = dft::GridSpec{};",
        ),
        (
            "grid.version == 1 && radius == 1.0 ? 0.0 : radius",
            "radius == 1.0 ? 0.0 : radius",
        ),
    ],
)
def test_native_grid_abi_controls_reject_transport_and_admission_mutations(
    tmp_path: Path, required_native_cxx: "NativeCxx", old: str, new: str
) -> None:
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    target = tmp_path / "src/methods/dft_method_preparation.cpp"
    source = target.read_text()
    assert old in source
    target.write_text(source.replace(old, new, 1))
    with pytest.raises(AssertionError, match="native grid ABI contract changed"):
        assert_native_grid_abi(tmp_path, tmp_path, required_native_cxx)


def test_grid_count_fails_closed_when_native_abi_lowering_moves(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    target = tmp_path / "src/methods/dft_method_preparation.cpp"
    source = target.read_text()
    old = "grid.radial_points = input.radial_points;"
    assert old in source
    target.write_text(
        source.replace(old, "grid.radial_points = input.radial_points + 1;", 1)
    )
    with pytest.raises(AssertionError, match="native grid ABI contract changed"):
        assert_native_grid_abi(tmp_path, tmp_path, required_native_cxx)


def test_module_import_binds_helpers_to_the_tool_checkout(tmp_path: Path) -> None:
    environment = {
        key: value for key, value in os.environ.items() if key != "PYTHONPATH"
    }
    environment["PYTHONPATH"] = str(ROOT)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import inspect; "
                "from tools.dft_mp_v1 import qualify_capacity as q; "
                "print(inspect.getfile(q.Atom))"
            ),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()).resolve().is_relative_to(ROOT / "python")


def test_report_rejects_a_helper_imported_outside_the_tool_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qualify_capacity, "Atom", Path)
    monkeypatch.setattr(qualify_capacity, "_PRELOADED_LOCAL_MODULES", frozenset())
    monkeypatch.setattr(qualify_capacity, "_DIRECT_SOURCE_EXECUTION", True)
    with pytest.raises(RuntimeError, match="outside the tool checkout"):
        qualify_capacity.build_report(ROOT)


def test_report_rejects_same_checkout_helper_source_changed_since_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = qualify_capacity._IMPORTED_HELPER_SOURCES["Atom"]
    monkeypatch.setitem(
        qualify_capacity._IMPORTED_HELPER_SOURCES,
        "Atom",
        (path, "0" * 64),
    )

    with pytest.raises(RuntimeError, match="helper source changed since import: Atom"):
        qualify_capacity._assert_local_imports()


def test_report_rejects_import_time_registry_manifest_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = qualify_capacity._IMPORTED_DATA_DEPENDENCIES["public_methods_manifest"]
    monkeypatch.setitem(
        qualify_capacity._IMPORTED_DATA_DEPENDENCIES,
        "public_methods_manifest",
        (path, "0" * 64),
    )

    with pytest.raises(
        RuntimeError,
        match="import-time data dependency changed: public_methods_manifest",
    ):
        qualify_capacity._assert_local_imports()


def test_report_requires_a_fresh_interpreter_after_checkout_head_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qualify_capacity, "_IMPORTED_TOOL_HEAD", "0" * 40)

    with pytest.raises(RuntimeError, match="start a fresh interpreter"):
        qualify_capacity._assert_local_imports()


def test_report_requires_a_fresh_interpreter_after_qualifier_source_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qualify_capacity, "_IMPORTED_TOOL_SOURCE_SHA256", "0" * 64)

    with pytest.raises(RuntimeError, match="qualifier source changed since import"):
        qualify_capacity._assert_local_imports()


def test_report_rejects_transitive_imported_module_source_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, _ = qualify_capacity._IMPORTED_LOCAL_MODULE_SOURCES[
        "generativeqc_compiler.dft.ao"
    ]
    monkeypatch.setitem(
        qualify_capacity._IMPORTED_LOCAL_MODULE_SOURCES,
        "generativeqc_compiler.dft.ao",
        (path, "0" * 64),
    )

    with pytest.raises(
        RuntimeError,
        match="imported module source changed: generativeqc_compiler.dft.ao",
    ):
        qualify_capacity._assert_local_imports()


def test_report_rejects_rebound_planner_ao_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        qualify_capacity.plan_tiles.__globals__,
        "jet_indices",
        lambda _: (),
    )

    with pytest.raises(RuntimeError, match="planner captured AO helper changed"):
        qualify_capacity._assert_local_imports()


def test_report_rejects_dependencies_preloaded_before_qualifier_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qualify_capacity, "_DIRECT_SOURCE_EXECUTION", True)
    monkeypatch.setattr(
        qualify_capacity,
        "_PRELOADED_LOCAL_MODULES",
        frozenset({"generativeqc_compiler.dft.plan"}),
    )
    with pytest.raises(RuntimeError, match="requires a fresh interpreter"):
        qualify_capacity.build_report(ROOT)


def test_imported_public_report_requires_direct_source_execution() -> None:
    with pytest.raises(RuntimeError, match="require direct source CLI execution"):
        qualify_capacity.build_report(ROOT)


def test_module_execution_cannot_emit_authoritative_report() -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "python")
    completed = subprocess.run(
        [sys.executable, "-m", "tools.dft_mp_v1.qualify_capacity"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode != 0
    assert "require direct source CLI execution" in completed.stderr


def test_report_reloads_basis_data_instead_of_reusing_a_stale_cache() -> None:
    baseline = next(case for case in report()["cases"] if case["id"] == "water")
    qualify_capacity._basis_pack.cache_clear()
    qualify_capacity._named_basis_record.cache_clear()
    pack = qualify_capacity._basis_pack()
    bases = pack["bases"]
    assert isinstance(bases, dict)
    shells = bases["def2-svp"]["elements"]["1"]
    coefficients = shells[0]["coefficients"]
    original = coefficients[0]
    coefficients[0] = "999.0"
    try:
        result = report()
    finally:
        coefficients[0] = original
        qualify_capacity._basis_pack.cache_clear()
        qualify_capacity._named_basis_record.cache_clear()

    water = next(case for case in result["cases"] if case["id"] == "water")
    assert water["identities"]["basis"] == baseline["identities"]["basis"]


def test_malformed_optional_aot_manifest_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def malformed_loader(*_: object, **__: object) -> object:
        raise KeyError("source_identity")

    monkeypatch.setattr(
        qualify_capacity, "load_stationary_aot_artifact", malformed_loader
    )
    result = qualify_capacity._artifact_verification(
        tmp_path,
        functional=0,
        spin="unpolarized",
        plan=object(),
    )

    assert result == {
        "status": "missing_or_invalid",
        "detail": "missing AOT manifest field: source_identity",
    }


def test_non_object_optional_aot_manifest_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def non_object_loader(*_: object, **__: object) -> object:
        raise AttributeError("'list' object has no attribute 'get'")

    monkeypatch.setattr(
        qualify_capacity, "load_stationary_aot_artifact", non_object_loader
    )
    result = qualify_capacity._artifact_verification(
        tmp_path,
        functional=0,
        spin="unpolarized",
        plan=object(),
    )

    assert result == {
        "status": "missing_or_invalid",
        "detail": "invalid AOT manifest schema: 'list' object has no attribute 'get'",
    }


def test_unreadable_optional_aot_artifact_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def unreadable_loader(*_: object, **__: object) -> object:
        raise PermissionError("access denied")

    monkeypatch.setattr(
        qualify_capacity, "load_stationary_aot_artifact", unreadable_loader
    )
    result = qualify_capacity._artifact_verification(
        tmp_path,
        functional=0,
        spin="unpolarized",
        plan=object(),
    )

    assert result == {
        "status": "missing_or_invalid",
        "detail": "access denied",
    }


@pytest.mark.parametrize("minimum,blocked", [(512, True), (511, False)])
def test_device_budget_requires_a_positive_minimum_remainder(
    minimum: int, blocked: bool
) -> None:
    limits = {
        "native_owner_capacity": {
            "atom_count": 128,
            "ao_count": 2048,
            "basis_primitive_count": 16384,
        },
        "ao_task_fallback_capacity": {
            "atom_count": 32,
            "ao_count": 128,
            "basis_primitive_count": 4096,
        },
        "grid_work_capacity": {"grid_points": 1 << 40, "grid_pair_visits": 2**64 - 1},
        "public_work_limits": {"grid_points": None, "grid_pair_visits": None},
        "tile_points": 256,
        "pending_grid_pair_visits": 100_000_000,
        "primitive_records": 16_000_000,
        "primitive_logical_metric_limit": 2**64 - 1,
        "additional_device_bytes": 512,
        "additional_host_bytes": 256,
    }
    failures = qualify_capacity._case_failures(
        {
            "atom_count": 1,
            "ao_count_spherical": 1,
            "basis_primitive_count": 1,
        },
        {
            "primitive_records": 1,
            "primitive_descriptor_peak_records": 1,
            "grid_points": 1,
            "grid_pair_visits": 1,
        },
        {
            "additional_device_peak_bound": 512,
            "minimum_additional_device_bytes": minimum,
            "additional_host_numeric_bound": 1,
        },
        limits,
    )

    assert [item["gate"] for item in failures] == (
        ["additional_device_budget"] if blocked else []
    )


def test_primitive_descriptor_budget_is_page_local_and_ordered_after_host() -> None:
    limits = {
        "native_owner_capacity": {
            "atom_count": 128,
            "ao_count": 2048,
            "basis_primitive_count": 16384,
        },
        "ao_task_fallback_capacity": {
            "atom_count": 32,
            "ao_count": 128,
            "basis_primitive_count": 4096,
        },
        "grid_work_capacity": {"grid_points": 1 << 40, "grid_pair_visits": 2**64 - 1},
        "public_work_limits": {"grid_points": None, "grid_pair_visits": None},
        "tile_points": 256,
        "pending_grid_pair_visits": 100_000_000,
        "primitive_records": 16_000_000,
        "primitive_logical_metric_limit": 2**64 - 1,
        "additional_device_bytes": 512,
        "additional_host_bytes": 256,
    }
    failures = qualify_capacity._case_failures(
        {
            "atom_count": 1,
            "ao_count_spherical": 1,
            "basis_primitive_count": 1,
        },
        {
            "primitive_records": 16_000_001,
            "primitive_descriptor_peak_records": 16_000_001,
            "grid_points": 1,
            "grid_pair_visits": 1,
        },
        {
            "additional_device_peak_bound": 1,
            "additional_host_numeric_bound": 1,
        },
        limits,
    )

    assert [item["gate"] for item in failures] == ["primitive_descriptor_page_budget"]


def test_logical_primitive_metric_retains_uint64_range_gate() -> None:
    limits = {
        "native_owner_capacity": {
            "atom_count": 128,
            "ao_count": 2048,
            "basis_primitive_count": 16384,
        },
        "ao_task_fallback_capacity": {
            "atom_count": 32,
            "ao_count": 128,
            "basis_primitive_count": 4096,
        },
        "grid_work_capacity": {"grid_points": 1 << 40, "grid_pair_visits": 2**64 - 1},
        "public_work_limits": {"grid_points": None, "grid_pair_visits": None},
        "tile_points": 256,
        "pending_grid_pair_visits": 100_000_000,
        "primitive_records": 16_000_000,
        "primitive_logical_metric_limit": 2**64 - 1,
        "additional_device_bytes": 512,
        "additional_host_bytes": 256,
    }
    failures = qualify_capacity._case_failures(
        {
            "atom_count": 1,
            "ao_count_spherical": 1,
            "basis_primitive_count": 1,
        },
        {
            "primitive_records": 2**64,
            "primitive_descriptor_peak_records": 1,
            "grid_points": 1,
            "grid_pair_visits": 1,
        },
        {
            "additional_device_peak_bound": 1,
            "additional_host_numeric_bound": 1,
        },
        limits,
    )

    assert [item["gate"] for item in failures] == ["primitive_logical_metric_range"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "GEOMETRY_MAX_SCRATCH_BYTES = 16777216",
            "GEOMETRY_MAX_SCRATCH_BYTES = 33554432",
        ),
        ("phased_becke: bool = False", "phased_becke: bool = True"),
    ],
)
def test_geometry_resource_budget_changes_fail_closed(
    tmp_path: Path, old: str, new: str
) -> None:
    source = (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    stationary_contract_tree(tmp_path, source)
    path = tmp_path / "python/generativeqc_compiler/method/stationary_resources.py"
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(RuntimeError, match="geometry-resource contract changed"):
        qualify_capacity._source_limits(tmp_path)


@pytest.mark.parametrize(
    "marker,old,new",
    [
        (
            "void launch_geometry(",
            "owner.becke_threads_per_point > 1",
            "false",
        ),
        (
            "void launch_geometry(",
            "geometry_lanes != view.npoint",
            "false",
        ),
        (
            "void launch_geometry(",
            "bool(owner.phased_storage)",
            "true",
        ),
        (
            "void launch_geometry(",
            "na >= (sizeof(StationaryPointValue) + 3 * sizeof(double) - 1) / (3 * sizeof(double))",
            "na >= 1",
        ),
        (
            "void launch_geometry(",
            "external_offset, scratch, phased.seeds, error);",
            "external_offset, partial, phased.seeds, error);",
        ),
        (
            "void launch_geometry(",
            (
                "external_offset, scratch, phased.seeds, error);\n"
                "    cuda_check(cudaPeekAtLastError());"
            ),
            "external_offset, scratch, phased.seeds, error);",
        ),
        (
            "void launch_geometry(",
            "geometry_cooperative_kernel<true, double>",
            "geometry_cooperative_kernel<false, double>",
        ),
        (
            "void launch_geometry(",
            "++owner.launches;\n    geometry_cooperative_kernel<true, double>",
            "/* producer launch omitted */\n    geometry_cooperative_kernel<true, double>",
        ),
    ],
)
def test_cooperative_native_schedule_contract_fails_closed(
    tmp_path: Path, marker: str, old: str, new: str, native_cxx: "NativeCxx"
) -> None:
    target = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    target.parent.mkdir(parents=True, exist_ok=True)
    native = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text(encoding="utf-8")
    position = native.index(old, native.index(marker))
    target.write_text(
        native[:position] + new + native[position + len(old) :], encoding="utf-8"
    )
    with pytest.raises(subprocess.CalledProcessError):
        assert_dispatch_contract(target.read_text(), tmp_path, native_cxx)


def current_admission_fixture() -> tuple[dict, dict, dict, dict]:
    limits = qualify_capacity._source_limits(ROOT)
    limits["public_work_limits"] = qualify_capacity._source_public_route(ROOT)[
        "whole_grid_work_limits"
    ]
    shape = {"atom_count": 2, "ao_count_spherical": 2, "basis_primitive_count": 2}
    requirements = {
        "primitive_records": 1,
        "primitive_descriptor_peak_records": 1,
        "grid_points": 1,
        "grid_pair_visits": 3,
    }
    memory = {
        "minimum_additional_device_bytes": 1,
        "additional_device_peak_bound": 1,
        "additional_host_numeric_bound": 1,
    }
    return limits, shape, requirements, memory


@pytest.mark.parametrize(
    "key,cap",
    [
        ("atom_count", 128),
        ("ao_count_spherical", 2048),
        ("basis_primitive_count", 16384),
    ],
)
def test_current_native_owner_capacity_inclusive_boundary(key: str, cap: int) -> None:
    limits, shape, requirements, memory = current_admission_fixture()
    shape[key] = cap
    assert qualify_capacity._case_failures(shape, requirements, memory, limits) == []
    # Isolate the descriptor check from the independent grid/buffer budgets.
    limits["pending_grid_pair_visits"] = 1 << 128
    shape[key] = 1 << 63
    failures = qualify_capacity._case_failures(shape, requirements, memory, limits)
    assert [failure["gate"] for failure in failures] == ["native_owner_capacity"]
    assert (
        failures[0]["owner"]["function"] == "stationary_cuda_requires_native_integrals"
    )


@pytest.mark.parametrize(
    "key,cap",
    [("grid_points", 1_000_000), ("grid_pair_visits", 100_000_000)],
)
def test_diagnostic_guards_are_optional_and_distinct_from_public_work(
    key: str, cap: int
) -> None:
    limits, shape, requirements, memory = current_admission_fixture()
    requirements[key] = cap
    assert (
        qualify_capacity._case_failures(
            shape, requirements, memory, limits, work_mode="diagnostic"
        )
        == []
    )
    requirements[key] += 1
    failures = qualify_capacity._case_failures(
        shape, requirements, memory, limits, work_mode="diagnostic"
    )
    assert len(failures) == 1
    assert failures[0]["required"] == cap + 1
    assert failures[0]["cap"] == cap
    assert failures[0]["owner"]["function"] == "plan_stationary_cuda_grid_work"
    assert qualify_capacity._case_failures(shape, requirements, memory, limits) == []


def test_public_complete_grid_still_enforces_pending_window_work() -> None:
    limits, shape, requirements, memory = current_admission_fixture()
    shape["atom_count"] = 96
    requirements.update(grid_points=2_359_296, grid_pair_visits=21_516_784_080)
    visits_per_tile = 2 * limits["tile_points"] * (96 * 95 // 2)
    limits["pending_grid_pair_visits"] = visits_per_tile
    assert qualify_capacity._case_failures(shape, requirements, memory, limits) == []
    limits["pending_grid_pair_visits"] -= 1
    failures = qualify_capacity._case_failures(shape, requirements, memory, limits)
    assert [failure["gate"] for failure in failures] == ["pending_grid_pair_budget"]
    assert failures[0]["required"] == visits_per_tile


@pytest.mark.parametrize(
    "key,cap", [("grid_points", 1 << 40), ("grid_pair_visits", 2**64 - 1)]
)
def test_public_work_retains_representable_capacity(key: str, cap: int) -> None:
    limits, shape, requirements, memory = current_admission_fixture()
    requirements[key] = cap
    assert qualify_capacity._case_failures(shape, requirements, memory, limits) == []
    requirements[key] += 1
    failures = qualify_capacity._case_failures(shape, requirements, memory, limits)
    assert [failure["gate"] for failure in failures] == ["grid_work_capacity"]


@pytest.mark.parametrize(
    "key,cap,native_value",
    [
        ("atom_count", 32, 33),
        ("ao_count_spherical", 128, 129),
        ("ao_count_spherical", 128, 1024),
        ("ao_count_spherical", 128, 1025),
        ("ao_count_spherical", 128, 1856),
        ("ao_count_spherical", 128, 2048),
        ("basis_primitive_count", 4096, 4097),
    ],
)
def test_native_required_domain_never_admits_ao_descriptor_fallback_work(
    key: str, cap: int, native_value: int
) -> None:
    limits, shape, requirements, memory = current_admission_fixture()
    shape[key] = cap
    assert not qualify_capacity.stationary_cuda_requires_native_integrals(
        atoms=shape["atom_count"],
        aos=shape["ao_count_spherical"],
        primitives=shape["basis_primitive_count"],
    )
    requirements["primitive_descriptor_peak_records"] = limits["primitive_records"] + 1
    assert [
        failure["gate"]
        for failure in qualify_capacity._case_failures(
            shape, requirements, memory, limits
        )
    ] == ["primitive_descriptor_page_budget"]
    # The public larger-domain route must succeed through complete native sources
    # or fail at runtime; the unused AO descriptor page is not its capacity gate.
    shape[key] = native_value
    assert qualify_capacity.stationary_cuda_requires_native_integrals(
        atoms=shape["atom_count"],
        aos=shape["ao_count_spherical"],
        primitives=shape["basis_primitive_count"],
    )
    assert qualify_capacity._case_failures(shape, requirements, memory, limits) == []


@pytest.mark.parametrize("reduction", ["combined", "separate"])
def test_paired_host_reserve_is_charged_before_inclusive_host_admission(
    monkeypatch: pytest.MonkeyPatch, reduction: str
) -> None:
    monkeypatch.setenv("GENERATIVEQC_DIRECT_FORCE_REDUCTION", reduction)
    result = report()
    row = next(
        row
        for row in result["rows"]
        if row["id"] == "pbe0/rks/water32/fp64_energy_forces"
    )
    memory = row["resource_requirements"]
    assert memory["stationary_native_integral_host_reserve_bytes"] == 4_901_696
    # Combined publishes three channels and Separate four, but neither may
    # discount the conservative paired-provider reserve or its v1 fallback.
    # Keep that reserve and add the separate grid binding once.
    assert memory["additional_host_numeric_bound"] == (
        197_098_400
        + (32 << 10)
        + 8 * (48 * 4096 + 7 * 768)
        - 8 * (12 * 768**2 + 2 * 768)
    )
    assert memory["additional_device_peak_bound"] == (
        memory["stationary_grid_device_peak_bound"]
        + memory["stationary_native_pair_reserve_bytes"]
    )
    assert memory["native_integral_device_budget"] == (
        memory["additional_device_budget"] - memory["stationary_grid_device_peak_bound"]
    )
    limits = result["admission_limits"]
    case = next(case for case in result["cases"] if case["id"] == "water32")
    limits["additional_host_bytes"] = memory["additional_host_numeric_bound"]
    assert qualify_capacity._case_failures(case["shape"], memory, memory, limits) == []
    limits["additional_host_bytes"] -= 1
    failures = qualify_capacity._case_failures(case["shape"], memory, memory, limits)
    assert [failure["gate"] for failure in failures] == ["additional_host_budget"]


def test_logical_primitive_work_and_native_work_are_method_specific() -> None:
    result = report()
    rows = {row["id"]: row for row in result["rows"]}
    pbe = rows["pbe/rks/water32/fp64_energy_forces"]["resource_requirements"]
    pbe0 = rows["pbe0/rks/water32/fp64_energy_forces"]["resource_requirements"]
    assert pbe["primitive_records"] == 2_963_193_862_608
    assert pbe0["primitive_records"] == 5_926_219_028_944
    for requirement in (pbe, pbe0):
        native = requirement["native_integral_admission"]
        assert native["required"] is True
        assert native["provider_and_budget_qualification"] == "NOT_RUN"
        assert native["stationary_primitive_records_if_native_complete"] == 4560
        assert native["ao_task_descriptors_if_native_complete"] == 0


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "STATIONARY_INDEX_MAX = (1 << 63) - 1",
            "STATIONARY_INDEX_MAX = (1 << 32) - 1",
        ),
        ("if scratch > GEOMETRY_MAX_SCRATCH_BYTES:", "if False:"),
        ("if result > _SIZE_MAX:", "if False:"),
        (
            "return atoms > 32 or aos > 128 or primitives > 4096",
            "return atoms > 96 or aos > 768 or primitives > 4096",
        ),
        (
            "if max_grid_points is not None and grid_points > max_grid_points:",
            "if max_grid_points is not None and grid_points >= max_grid_points:",
        ),
        ("if tile_visits > max_pending_pair_visits:", "if False:"),
        (
            "yield begin, min(begin + self.chunk_points, self.grid_points)",
            "yield begin, min(begin + self.chunk_points - 1, self.grid_points)",
        ),
        ("2 * chunk_points * pairs,", "chunk_points * pairs,"),
        ("+ 48 * atoms", "+ 24 * atoms"),
    ],
)
def test_current_resource_admission_and_work_changes_fail_closed(
    tmp_path: Path, old: str, new: str
) -> None:
    stationary_contract_tree(
        tmp_path, (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    )
    path = tmp_path / "python/generativeqc_compiler/method/stationary_resources.py"
    source = path.read_text()
    assert old in source
    path.write_text(source.replace(old, new, 1))
    with pytest.raises(RuntimeError, match="geometry-resource contract changed"):
        qualify_capacity._source_limits(tmp_path)


def test_stationary_policy_helpers_and_defaults_behave_as_contracted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute stationary CUDA policy resolvers and signature defaults directly."""
    import inspect

    from generativeqc import _stationary_cuda as runtime
    from generativeqc import _stationary_cuda_planning as planning
    from generativeqc import _stationary_cuda_policies as policies
    from generativeqc_compiler.dft.ao_map_plan import ExactAoMapResources

    # Phased Becke automatic threshold at 48 atoms, with explicit boolean overrides.
    assert policies._resolve_phased_becke_policy(1, None) is False
    assert policies._resolve_phased_becke_policy(47, None) is False
    assert policies._resolve_phased_becke_policy(48, None) is True
    assert policies._resolve_phased_becke_policy(96, None) is True
    assert policies._resolve_phased_becke_policy(96, False) is False
    assert policies._resolve_phased_becke_policy(4, True) is True
    with pytest.raises(ValueError, match="positive integer"):
        policies._resolve_phased_becke_policy(0, None)
    with pytest.raises(TypeError, match="boolean or None"):
        policies._resolve_phased_becke_policy(48, 1)  # type: ignore[arg-type]

    # Becke primitive policy defaults off and distinguishes coefficient vs adjoint modes.
    monkeypatch.delenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", raising=False)
    assert policies._resolve_becke_primitive_policy() is False
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "coefficients")
    assert policies._resolve_becke_primitive_policy() is True
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "normalized-adjoints")
    assert policies._resolve_becke_primitive_policy() == 2
    assert policies._resolve_becke_primitive_policy(False) is False
    assert policies._resolve_becke_primitive_policy(True) is True
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "invalid")
    with pytest.raises(ValueError, match="Becke primitive mode"):
        policies._resolve_becke_primitive_policy()

    # Becke zero-seed policy defaults to None (legacy-safe) with explicit on/off control.
    monkeypatch.delenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", raising=False)
    assert policies._resolve_becke_zero_seed_policy() is None
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", "off")
    assert policies._resolve_becke_zero_seed_policy() is False
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", "on")
    assert policies._resolve_becke_zero_seed_policy() is True
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", "auto")
    with pytest.raises(ValueError, match="Becke zero-seed mode"):
        policies._resolve_becke_zero_seed_policy()

    # Restricted point policy defaults on with explicit opt-out and legacy env fallback.
    monkeypatch.delenv("GENERATIVEQC_STATIONARY_RESTRICTED_POINT", raising=False)
    monkeypatch.delenv("GENERATIVEQC_STATIONARY_PBE0_RESTRICTED_POINT", raising=False)
    assert policies._resolve_restricted_point_policy() is True
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_PBE0_RESTRICTED_POINT", "off")
    assert policies._resolve_restricted_point_policy() is False
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_RESTRICTED_POINT", "on")
    assert policies._resolve_restricted_point_policy() is True
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_RESTRICTED_POINT", "invalid")
    with pytest.raises(ValueError, match="restricted point mode"):
        policies._resolve_restricted_point_policy()

    # Density jet counts admit 1 component for LDA and 4 for GGA/meta-GGA/unknown codes.
    assert policies._stationary_density_jet_count(0) == 1
    assert policies._stationary_density_jet_count(1) == 4
    assert policies._stationary_density_jet_count(2) == 4
    assert policies._stationary_density_jet_count(9999) == 4

    # Device and host AO map reserves never spend the dense fallback or provider reserve.
    layout = SimpleNamespace(
        grid_plan=SimpleNamespace(peak_bytes=100),
        source_resources=SimpleNamespace(allocation_bytes=200),
        tensor_plans={"t": SimpleNamespace(peak_bytes=50)},
        native_geometry_reserve=75,
    )
    assert planning._stationary_device_ao_map_reserve(layout, 64, 1000) == 64
    assert planning._stationary_device_ao_map_reserve(layout, 64, 460) == 35
    assert planning._stationary_device_ao_map_reserve(layout, 64, 425) == 0
    assert planning._stationary_device_ao_map_reserve(layout, 64, 300) == 0
    assert planning._stationary_ao_map_reserve(None, 64, 100, 200) == 0
    assert planning._stationary_ao_map_reserve(1e-16, 64, 150, 200) == 50
    with pytest.raises(ValueError, match="additional-host byte budget exceeded"):
        planning._stationary_ao_map_reserve(1e-16, 64, 201, 200)

    # Exact bitmask resource accounting enforces exact peak bounds and fails closed on overflow.
    plan = ExactAoMapResources(768, 7_962_624, 256)
    assert plan.admitted_bytes(plan.numeric_peak_bound_bytes) == (
        plan.numeric_peak_bound_bytes
    )
    assert plan.admitted_bytes(plan.numeric_peak_bound_bytes - 1) == 0

    # Public diagnostic defaults remain strict FP64 and dense no-map.
    sig = inspect.signature(runtime.complete_rks_cuda_gradient_diagnostic)
    assert sig.parameters["resident_ao_cutoff"].default is None
    assert sig.parameters["resident_ao_producer"].default == "sampled-jets"
    assert sig.parameters["resident_ao_max_active_fraction"].default == 1.0
    assert sig.parameters["fp32_semilocal_geometry"].default is False
    assert sig.parameters["max_grid_points"].default == 1_000_000
    assert sig.parameters["max_grid_pair_visits"].default == 100_000_000
    assert sig.parameters["max_pending_grid_tiles"].default == 64
    assert sig.parameters["max_pending_grid_pair_visits"].default == 100_000_000
    assert sig.parameters["max_primitive_records"].default == 16_000_000


@pytest.mark.parametrize("points,blocked", [(0, True), (1, False)])
def test_empty_grid_rejected_but_one_atom_zero_pair_work_is_valid(
    points: int, blocked: bool
) -> None:
    limits, shape, requirements, memory = current_admission_fixture()
    shape["atom_count"] = 1
    requirements.update(grid_points=points, grid_pair_visits=0)
    failures = qualify_capacity._case_failures(shape, requirements, memory, limits)
    assert [failure["gate"] for failure in failures] == (
        ["grid_work_capacity"] if blocked else []
    )


def test_local_ao_capacity_stays_global_and_pair_work_stays_complete() -> None:
    """Admitting local panels is not authority to shrink the fixed upper bound."""
    limits = qualify_capacity._source_limits(ROOT)
    assert "active_ao_capacity=n" in limits["grid_plan_definition"]
    assert "grid_plan.host_bytes" in limits["host_bound_definition"]
    assert limits["grid_pair_visits_definition"] == "grid_work.grid_pair_visits"


@pytest.mark.parametrize("atoms", [24, 96])
def test_normalized_adjoint_request_preserves_resource_accounting(
    monkeypatch: pytest.MonkeyPatch, atoms: int
) -> None:
    """Mode two shares primitive storage but retains its distinct request ID."""
    basis = SimpleNamespace(
        natom=atoms,
        nao=8 * atoms,
        nprimitive=16 * atoms,
        numeric_bytes=10_000,
        packed=SimpleNamespace(size=1000),
    )
    results = []
    for mode, request in (("coefficients", True), ("normalized-adjoints", 2)):
        monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", mode)
        limits = qualify_capacity._source_limits(ROOT)
        assert limits["becke_primitive_requested"] == request
        assert type(limits["becke_primitive_requested"]) is type(request)
        memory, _ = qualify_capacity._method_resources(
            basis, atom_count=atoms, functional=0, spin="unpolarized", limits=limits
        )
        results.append(memory)
    assert results[0] == results[1]
    # Small retained domains keep the bounded route even when mode two is requested.
    assert (results[1]["stationary_phased_becke_bytes"] > 0) is (atoms == 96)


def test_metric_delta_differences_per_call_work_and_preserves_capabilities() -> None:
    """_metric_delta subtracts cumulative work counters without altering capabilities."""
    from generativeqc import _stationary_cuda_prepared as runtime

    counters = (
        "h2d_bytes",
        "d2h_bytes",
        "launches",
        "primitive_records",
        "xc_points",
        "grid_pair_visits",
        "task_descriptors",
        "task_batches",
        "becke_zero_seed_points",
        "becke_binary_scaled_batches",
        "becke_binary_scaled_points",
        "restricted_point_batches",
        "restricted_point_count",
        "general_point_batches",
        "general_point_count",
        "fp32_geometry_batches",
        "fp32_geometry_points",
    )
    before = {name: 10 for name in counters}
    before["fp32_geometry_supported"] = True
    after = {name: 10 + index + 1 for index, name in enumerate(counters)}
    after["fp32_geometry_supported"] = True

    delta = runtime._metric_delta(after, before)
    for index, name in enumerate(counters):
        assert delta[name] == index + 1
    assert delta["fp32_geometry_supported"] is True


@pytest.mark.parametrize(
    "marker,old,new,gate",
    [
        (
            "struct Owner {",
            "becke_zero_seed_requested = true",
            "becke_zero_seed_requested = false",
            "native_owner_sha256",
        ),
        (
            "int stationary_create(",
            "reinterpret_cast<unsigned char*>(p->context.error) + 8",
            "reinterpret_cast<unsigned char*>(p->context.error) + 256",
            "native_create_sha256",
        ),
        (
            "int stationary_create(",
            "p->becke_zero_seed_points, 0, sizeof(unsigned long long)",
            "p->becke_zero_seed_points, 0, 0",
            "native_create_sha256",
        ),
        (
            "int stationary_reset(",
            "p->geometry_tolerance = tolerance;",
            "p->geometry_tolerance = 1e-12;",
            "native_reset_sha256",
        ),
        (
            "int stationary_geometry_reset(",
            "p->geometry_tolerance = tolerance;",
            "p->geometry_tolerance = 1e-12;",
            "native_geometry_reset_sha256",
        ),
    ],
)
def test_zero_seed_native_contract_fails_closed(
    tmp_path: Path, marker: str, old: str, new: str, gate: str, native_cxx: "NativeCxx"
) -> None:
    """Keep elision inside its admitted mode, existing control storage and lifetime."""
    target = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    target.parent.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text()
    position = source.index(old, source.index(marker))
    target.write_text(source[:position] + new + source[position + len(old) :])
    if gate in ("native_reset_sha256", "native_geometry_reset_sha256"):
        with pytest.raises(subprocess.CalledProcessError):
            assert_reset_contract(target.read_text(), tmp_path, native_cxx)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            assert_native_create_contract(target.read_text(), tmp_path, native_cxx)


@pytest.mark.parametrize(
    "marker,old,new",
    [
        (
            "void launch_geometry(",
            "!external && stationary_restricted_point_selected(restricted_point)",
            "restricted_point",
        ),
        (
            "void launch_geometry(",
            "phased_active &&\n      na >=",
            "phased_active ||\n      na >=",
        ),
    ],
)
def test_restricted_point_capacity_controls_remain_source_bound(
    tmp_path: Path,
    marker: str,
    old: str,
    new: str,
    native_cxx: "NativeCxx",
) -> None:
    """Retain capability/seed and existing-scratch admission in compiled dispatch."""
    target = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    target.parent.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text()
    position = source.index(old, source.index(marker))
    target.write_text(source[:position] + new + source[position + len(old) :])
    with pytest.raises(subprocess.CalledProcessError):
        assert_dispatch_contract(target.read_text(), tmp_path, native_cxx)


@pytest.mark.parametrize("atoms", [24, 96])
def test_zero_seed_override_preserves_dense_capacity(
    monkeypatch: pytest.MonkeyPatch, atoms: int
) -> None:
    """Removed evaluated pairs do not free a retained panel or a launch domain."""
    basis = SimpleNamespace(
        natom=atoms,
        nao=8 * atoms,
        nprimitive=16 * atoms,
        numeric_bytes=10_000,
        packed=SimpleNamespace(size=1000),
    )
    monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "normalized-adjoints")
    results = []
    for mode in ("off", "on"):
        monkeypatch.setenv("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED", mode)
        limits = qualify_capacity._source_limits(ROOT)
        results.append(
            qualify_capacity._method_resources(
                basis, atom_count=atoms, functional=0, spin="unpolarized", limits=limits
            )
        )
    assert results[0] == results[1]


@pytest.mark.parametrize(
    "marker,old,new,gate",
    [
        (
            "struct Owner {",
            "(!becke_binary_scaled_automatic ||",
            "(true ||",
            "native_owner_sha256",
        ),
        (
            "int stationary_create(",
            "p->becke_binary_scaled_requested = binary_scaled_requested;",
            "p->becke_binary_scaled_requested = true;",
            "native_create_sha256",
        ),
        (
            "void launch_geometry(",
            "launch_phased_becke_normalize<false>",
            "launch_phased_becke_normalize<true>",
            "native_launch_geometry_sha256",
        ),
    ],
)
def test_binary_scaled_becke_contract_fails_closed(
    tmp_path: Path,
    marker: str,
    old: str,
    new: str,
    gate: str,
    native_cxx: "NativeCxx",
) -> None:
    """Bind bounded admission and dispatch via compiled host contracts."""
    target = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    target.parent.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text()
    position = source.index(old, source.index(marker))
    target.write_text(source[:position] + new + source[position + len(old) :])
    if gate == "native_launch_geometry_sha256":
        with pytest.raises(subprocess.CalledProcessError):
            assert_dispatch_contract(target.read_text(), tmp_path, native_cxx)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            assert_native_create_contract(target.read_text(), tmp_path, native_cxx)


def test_capacity_provenance_tracks_benign_owner_source_changes(tmp_path: Path) -> None:
    """Owner bytes remain visible without making harmless edits acceptance gates.

    Scientific behavior is exercised by executable behavioral and compiled C++
    contracts; benign refactors and comments update recorded provenance only.
    """
    stationary_contract_tree(
        tmp_path, (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    )
    copy_contract_files(
        tmp_path,
        (
            *PUBLIC_ROUTE_FILES,
            *SPD_CONTRACT_FILES,
            *GRID_CONTRACT_FILES,
            "python/generativeqc_compiler/dft/ao.py",
            "python/generativeqc/_model_resolution.py",
            "python/generativeqc/basis.py",
            "python/generativeqc/_calculator_native.py",
        ),
    )
    snapshot_before = qualify_capacity._snapshot_functional_contract(tmp_path)
    limits_before = qualify_capacity._source_limits(tmp_path)[
        "primitive_page_contract_sha256"
    ]
    route_before = qualify_capacity._source_public_route(tmp_path)
    basis_before = qualify_capacity._basis_layout_contract(tmp_path)
    spd_before = qualify_capacity._spd_expansion_contract(tmp_path)
    grid_before = qualify_capacity._grid_count_contract(tmp_path)

    # Apply benign comment edits across Python and C++ owners that were
    # previously gated by hardcoded *_CONTRACT_SHA256 pins.
    for relative, class_name, name in (
        ("python/generativeqc/_ks_snapshot.py", "NativeKsSnapshot", "__init__"),
        ("python/generativeqc/_ks_snapshot.py", "NativeKsSnapshot", "decode"),
        ("python/generativeqc/batch.py", "PreparedBatch", "_public_dft_cuda_force"),
        (
            "python/generativeqc/_stationary_cuda.py",
            None,
            "_complete_rks_cuda_gradient_diagnostic",
        ),
        (
            "python/generativeqc/_stationary_cuda.py",
            None,
            "complete_rks_cuda_gradient_diagnostic",
        ),
        ("python/generativeqc/_stationary_cuda_policies.py", None, "_layout"),
        ("python/generativeqc/_model_resolution.py", None, "snapshot_basis"),
        ("python/generativeqc_compiler/dft/ao.py", "NativeAO", "__init__"),
    ):
        path = tmp_path / relative
        source = path.read_text()
        nodes = ast.parse(source).body
        if class_name is not None:
            nodes = next(
                node
                for node in nodes
                if isinstance(node, ast.ClassDef) and node.name == class_name
            ).body
        owner = next(
            node
            for node in nodes
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        lines = source.splitlines(keepends=True)
        lines.insert(
            owner.body[0].lineno - 1,
            " " * (owner.col_offset + 4)
            + "# A harmless owner comment changes provenance only.\n",
        )
        path.write_text("".join(lines))

    for relative in (
        "python/generativeqc/_snapshot_grid_cache.py",
        "python/generativeqc_compiler/dft/ao_map_plan.py",
    ):
        path = tmp_path / relative
        path.write_text(path.read_text() + "\n# Harmless provenance comment.\n")

    for relative, marker in (
        ("src/dft/stationary_gradient_cuda.cuh", "int stationary_tasks("),
        ("src/methods/dft_method.cpp", "dft::MolecularGrid ks_molecular_grid("),
        ("src/dft/ao_grid.cpp", "AoBasis::AoBasis("),
        (
            "src/dft/bridge.cpp",
            "GENERATIVEQC_API int generativeqc_grid_basis_create_v1",
        ),
        (
            "src/molecule/basis.hpp",
            "[[nodiscard]] constexpr std::size_t shell_ao_count(",
        ),
    ):
        path = tmp_path / relative
        source = path.read_text()
        pos = source.index("{", source.index(marker)) + 1
        path.write_text(
            source[:pos] + "\n// Harmless provenance comment.\n" + source[pos:]
        )

    snapshot_after = qualify_capacity._snapshot_functional_contract(tmp_path)
    limits_after = qualify_capacity._source_limits(tmp_path)[
        "primitive_page_contract_sha256"
    ]
    route_after = qualify_capacity._source_public_route(tmp_path)
    basis_after = qualify_capacity._basis_layout_contract(tmp_path)
    spd_after = qualify_capacity._spd_expansion_contract(tmp_path)
    grid_after = qualify_capacity._grid_count_contract(tmp_path)

    assert snapshot_before["init_sha256"] != snapshot_after["init_sha256"]
    assert snapshot_before["decode_sha256"] != snapshot_after["decode_sha256"]
    assert snapshot_before["grid_cache_sha256"] != snapshot_after["grid_cache_sha256"]
    assert (
        limits_before["endpoint_owner_sha256"] != limits_after["endpoint_owner_sha256"]
    )
    assert (
        limits_before["public_wrapper_sha256"] != limits_after["public_wrapper_sha256"]
    )
    assert limits_before["native_tasks_sha256"] != limits_after["native_tasks_sha256"]
    assert (
        limits_before["exact_ao_map_resources_sha256"]
        != limits_after["exact_ao_map_resources_sha256"]
    )
    assert (
        route_before["cuda_force_method_sha256"]
        != route_after["cuda_force_method_sha256"]
    )
    assert (
        route_before["whole_grid_work_limits"] == route_after["whole_grid_work_limits"]
    )
    assert (
        basis_before["native_ao_constructor_contract_sha256"]
        != basis_after["native_ao_constructor_contract_sha256"]
    )
    assert (
        basis_before["basis_snapshot_contract_sha256"]
        != basis_after["basis_snapshot_contract_sha256"]
    )
    assert (
        spd_before["stationary_layout_contract_sha256"]
        != spd_after["stationary_layout_contract_sha256"]
    )
    assert (
        spd_before["ao_packer_contract_sha256"]
        != spd_after["ao_packer_contract_sha256"]
    )
    assert (
        spd_before["ao_pack_bridge_contract_sha256"]
        != spd_after["ao_pack_bridge_contract_sha256"]
    )
    assert (
        spd_before["native_shell_ao_count_contract_sha256"]
        != spd_after["native_shell_ao_count_contract_sha256"]
    )
    assert (
        grid_before["native_cuda_grid_route_sha256"]
        != grid_after["native_cuda_grid_route_sha256"]
    )


def test_hybrid_predicate_reordering_changes_only_report_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refactor-equivalent guards retain admission without a historical body pin."""
    import test_dft_mp_v1_hybrid_route as route

    copy_contract_files(tmp_path, PUBLIC_ROUTE_FILES)
    before = qualify_capacity._source_public_route(tmp_path)
    path = tmp_path / "python/generativeqc/_calculator_execution.py"
    source, assignments, _ = route._nodes()
    predicate = assignments["cuda_hybrid_force"]
    original = ast.get_source_segment(source, predicate)
    assert original is not None
    reordered = original.replace(
        'self._device_name == "cuda"\n            and (',
        'self._ks_options is not None\n            and self._device_name == "cuda"\n            and (',
        1,
    ).replace(
        "\n            and self._ks_options is not None",
        "",
        1,
    )
    assert reordered != original
    path.write_text(source.replace(original, reordered, 1))
    after = qualify_capacity._source_public_route(tmp_path)
    assert before.pop("global_hybrid_force_predicate_sha256") != after.pop(
        "global_hybrid_force_predicate_sha256"
    )
    assert before == after
    # Execute the reordered real predicate, including its retained safety guards.
    monkeypatch.setattr(route, "ROOT", tmp_path)
    for precision in (route._native.PRECISION_FP64, route._native.PRECISION_AUTO):
        for method in ("PBE0", "B3LYP", "M06-2X", "MN15"):
            assert route._promoted(precision=precision, method=method)
            for blocked in (
                "cpu",
                "ecp",
                "unqualified-ecp",
                "missing-options",
                "reference-xc",
            ):
                expected = (
                    blocked == "ecp" and precision == route._native.PRECISION_FP64
                )
                assert (
                    route._promoted(precision=precision, method=method, blocked=blocked)
                    is expected
                )
        for method in ("PBE", "CAM-B3LYP", "WB97M-V"):
            assert not route._promoted(precision=precision, method=method)


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
@pytest.mark.parametrize("fitted_range", (False, True))
def test_snapshot_range_identity_uses_live_proof_not_environment(
    monkeypatch: pytest.MonkeyPatch, spin: str, fitted_range: bool
) -> None:
    """Execute real decode/proof transport with a detached host wire fixture."""
    import ctypes as ct

    from generative_compiler.common.provenance import canonical_hash
    from generativeqc._ks_snapshot import NativeKsSnapshot
    from generativeqc.ks import ks_range_exchange_parameters
    from test_libxc_snapshot_decode_identity import _decode_fixture

    class Source(SimpleNamespace):
        range_density_fitted = NativeKsSnapshot.range_density_fitted

    options, original, basis, grid = _decode_fixture(
        "wb97m-v", spin, selection="default"
    )
    source = Source(**vars(original))
    # Rebind the fixture method to the cloned owner that decode populates.
    source._decode_nonlocal_grid = NativeKsSnapshot._decode_nonlocal_grid.__get__(
        source
    )
    source._batch._batch = source._batch._context = source._handle = None
    source._batch._calculator._screening_tolerance = 1e-12
    source._density_fitting_requested = True
    source.fock_provider_proof = lambda: ("density-fitted", "density-fitted", 1e-10)
    proof = SimpleNamespace(approximation=int(fitted_range), reads=0)

    def read_range(batch: object, handle: object, result: object) -> int:
        proof.reads += 1
        ct.cast(result, ct.POINTER(ct.c_uint32))[0] = proof.approximation
        return 0

    def read_model(batch: object, handle: object, result: object, count: int) -> int:
        nlc = options.execution_plan.nonlocal_correlation
        assert nlc is not None
        values = (
            *ks_range_exchange_parameters(options.method_ir),
            1.0,
            float(nlc.spec.b),
            float(nlc.spec.c),
            float(nlc.coefficient),
            1.0,
            1e-12,
        )
        assert count == len(values)
        for index, value in enumerate(values):
            result[index] = value
        return 0

    source._library.generativeqc_ks_snapshot_range_provider_v1 = read_range
    source._library.generativeqc_ks_snapshot_nonlocal_model_v1 = read_model
    identities = []
    for environment in ("df", "direct"):
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", environment)
        identity = NativeKsSnapshot.decode(source, basis, grid)["identity"]
        identities.append(identity)
        assert identity.provider_identity == canonical_hash(
            {
                "provider": "native-cpu-density-fitted-jk-fp64",
                "owner": 1,
                "device": -1,
                "metric_relative_threshold": 1e-10,
                "method_ir": source.method_ir.identity,
                "coefficients": source.coefficients,
                "native_model_terms": source.model_terms,
                "nonlocal_density_policy": source.nonlocal_density_policy,
                "range_exchange_approximation": "density-fitted"
                if fitted_range
                else "exact",
            }
        )
    assert proof.reads > 0
    assert identities[0] == identities[1]
    proof.approximation = int(not fitted_range)
    changed = NativeKsSnapshot.decode(source, basis, grid)["identity"]
    assert changed.model_identity != identities[0].model_identity
    assert changed.provider_identity != identities[0].provider_identity
    proof.approximation = 99
    with pytest.raises(ValueError, match="unknown native LR approximation"):
        NativeKsSnapshot.decode(source, basis, grid)
    del source._library.generativeqc_ks_snapshot_range_provider_v1
    with pytest.raises(NotImplementedError, match="LR approximation proof"):
        NativeKsSnapshot.decode(source, basis, grid)


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_snapshot_without_range_exchange_needs_no_range_proof(
    monkeypatch: pytest.MonkeyPatch, spin: str
) -> None:
    """Non-RSH identity stays independent of an irrelevant process selector."""
    from generativeqc._ks_snapshot import NativeKsSnapshot
    from test_libxc_snapshot_decode_identity import _decode_fixture

    class Source(SimpleNamespace):
        range_density_fitted = NativeKsSnapshot.range_density_fitted

    _, original, basis, grid = _decode_fixture("pbe", spin, selection="default")
    source = Source(**vars(original))
    # Rebind the fixture method to the cloned owner that decode populates.
    source._decode_nonlocal_grid = NativeKsSnapshot._decode_nonlocal_grid.__get__(
        source
    )
    identities = []
    for environment in ("df", "direct"):
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", environment)
        identities.append(NativeKsSnapshot.decode(source, basis, grid)["identity"])
    assert identities[0] == identities[1]


def test_native_capacity_execution_covers_current_owner_and_arena(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    source = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text()
    assert_native_allocation_contract(source, tmp_path, required_native_cxx)
    assert_native_create_contract(source, tmp_path, required_native_cxx)


@pytest.mark.parametrize(
    "old,new",
    [
        ("if (bytes > budget)", "if (bytes >= budget)"),
        ("p->atomic_radii = take(na);", "p->atomic_radii = take(na - 1);"),
        ("take(na + 1)", "take(na)"),
        ("if (!center_bytes) throw;", "throw;"),
        ("catch (const DeviceAllocationError&)", "catch (const std::exception&)"),
        ("if (work > max_page_primitive_work)", "if (false)"),
        (
            "if (work > std::numeric_limits<uint64_t>::max() - primitive_count)",
            "if (false)",
        ),
    ],
)
def test_native_capacity_execution_rejects_resource_and_failure_drift(
    tmp_path: Path, required_native_cxx: "NativeCxx", old: str, new: str
) -> None:
    source = (ROOT / "src/dft/stationary_gradient_cuda.cuh").read_text()
    assert source.count(old) == 1
    with pytest.raises(subprocess.CalledProcessError):
        assert_native_create_contract(
            source.replace(old, new), tmp_path, required_native_cxx
        )


def test_capacity_resource_provenance_allows_benign_source_edits(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    stationary_contract_tree(
        tmp_path, (ROOT / "python/generativeqc/_stationary_cuda.py").read_text()
    )
    before = qualify_capacity._source_limits(tmp_path)["primitive_page_contract_sha256"]
    resources = tmp_path / "python/generativeqc_compiler/method/stationary_resources.py"
    resources.write_text(resources.read_text() + "\n# Provenance-only comment.\n")
    native = tmp_path / "src/dft/stationary_gradient_cuda.cuh"
    source = native.read_text()
    for marker in ("struct Owner {", "size_t allocation(", "int stationary_create("):
        position = source.index("{", source.index(marker)) + 1
        source = (
            source[:position] + "\n// Provenance-only comment.\n" + source[position:]
        )
    native.write_text(source)
    after = qualify_capacity._source_limits(tmp_path)["primitive_page_contract_sha256"]
    changed = {
        "geometry_resources_sha256",
        "native_owner_sha256",
        "native_allocation_sha256",
        "native_create_sha256",
    }
    assert {key for key in before if before[key] != after[key]} == changed
    assert_native_allocation_contract(source, tmp_path, required_native_cxx)
    assert_native_create_contract(source, tmp_path, required_native_cxx)


def test_resource_semantics_accept_capability_based_targets() -> None:
    qualify_capacity._geometry_resource_contract(
        ROOT / "python/generativeqc_compiler/method/stationary_resources.py"
    )


@pytest.mark.parametrize(
    "old,new",
    [
        ("+ (5 + 3 * sources) * atoms", "+ (3 + 3 * sources) * atoms"),
        ("+ 1  # atom prefix offsets", "+ 0  # atom prefix offsets"),
        ("if required <= budget_bytes - allocation - center_bytes:", "if True:"),
        ("except ValueError as error:", "except Exception as error:"),
        (
            "type(atoms) is int and atoms >= 12",
            'type(atoms) is int and target.architecture == "sm_120" and atoms >= 12',
        ),
        (
            "and target.maximum_threads_per_block >= BECKE_COOPERATIVE_THREADS",
            "and True",
        ),
        (
            "min(\n            target.shared_memory_per_block, target.tuning_maximum_shared_bytes\n        )",
            "target.shared_memory_per_block",
        ),
        (
            "min(\n            target.shared_memory_per_block, target.tuning_maximum_shared_bytes\n        )",
            "target.tuning_maximum_shared_bytes",
        ),
    ],
)
def test_resource_semantics_reject_missing_panels_and_unbounded_fallback(
    tmp_path: Path, old: str, new: str
) -> None:
    relative = "python/generativeqc_compiler/method/stationary_resources.py"
    copy_contract_files(tmp_path, (relative,))
    target = tmp_path / relative
    source = target.read_text()
    assert source.count(old) == 1
    target.write_text(source.replace(old, new))
    with pytest.raises(RuntimeError, match="geometry-resource contract changed"):
        qualify_capacity._geometry_resource_contract(target)


def test_native_grid_abi_provenance_accepts_benign_reader_edits(
    tmp_path: Path, required_native_cxx: "NativeCxx"
) -> None:
    copy_contract_files(tmp_path, GRID_CONTRACT_FILES)
    before = qualify_capacity._grid_count_contract(tmp_path)
    target = tmp_path / "src/methods/dft_method_preparation.cpp"
    source = target.read_text()
    marker = "dft::GridSpec ks_grid_options("
    position = source.index("{", source.index(marker)) + 1
    target.write_text(
        source[:position] + "\n// Provenance-only comment.\n" + source[position:]
    )
    after = qualify_capacity._grid_count_contract(tmp_path)
    assert {key for key in before if before[key] != after[key]} == {
        "native_grid_abi_sha256"
    }
    assert_native_grid_abi(tmp_path, tmp_path, required_native_cxx)


@pytest.mark.parametrize(
    "old,new",
    [
        ("state._source.check_current()", "None"),
        ("device=resident.device", "device=0"),
        ("grid.geometry_generation,", "0,"),
        ("float(cutoff),", "1e-16,"),
        (
            "if owner is None or (prepared is not None and prepared._resident_ao_map_key != key):",
            "if owner is None:",
        ),
        ("owner.reset_work()", "None"),
        ("        owner = None\n", "        pass\n"),
        ("prepared._resident_ao_maps = None", "None"),
        ("prepared._resident_ao_map_key = None", "None"),
    ],
)
def test_resident_ao_binding_witness_rejects_lifecycle_drift(
    old: str, new: str
) -> None:
    from tools.dft_mp_v1.prepared_contracts import check_resident_ao_binding

    source = (ROOT / "python/generativeqc/_stationary_cuda_planning.py").read_text()
    owner = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_stationary_resident_ao_cache"
    )
    check_resident_ao_binding(owner)
    segment = ast.get_source_segment(source, owner)
    assert segment is not None and old in segment
    changed = ast.parse(segment.replace(old, new)).body[0]
    with pytest.raises(
        RuntimeError, match="resident AO policy lifecycle contract changed"
    ):
        check_resident_ao_binding(changed)


@pytest.mark.parametrize("helper", ("configure", "renamed_admission"))
@pytest.mark.parametrize("delegated", (False, True))
def test_discovery_preserves_executable_admission(helper: str, delegated: bool) -> None:
    body = "        semilocal_force = allowed\n        return semilocal_force\n"
    source = (
        "class Calculator:\n"
        "    def __init__(self, allowed):\n"
        + (
            f"        self.result = self.{helper}(allowed)\n"
            f"    def {helper}(self, allowed):\n"
            if delegated
            else ""
        )
        + body
    )
    owner = force_admission_owner(source)
    # Execute the discovered admission over both positive and negative inputs,
    # rather than requiring a particular helper name or source fingerprint.
    namespace = {}
    exec(compile(source, "<admission-fixture>", "exec"), namespace)  # noqa: S102 - owned fixture
    cls = namespace["Calculator"]
    for allowed in (False, True):
        obj = object.__new__(cls)
        assert getattr(obj, owner.name)(allowed) is allowed


@pytest.mark.parametrize("mode", ("unreachable", "nested-only", "ambiguous"))
def test_discovery_rejects_unreachable_or_ambiguous_admission(mode: str) -> None:
    call = {
        "unreachable": "        pass\n",
        "nested-only": "        def later():\n            self.hidden(True)\n",
        "ambiguous": "        self.hidden(True)\n        self.other(True)\n",
    }[mode]
    source = (
        "class Calculator:\n    def __init__(self):\n"
        + call
        + "    def hidden(self, allowed):\n        semilocal_force = allowed\n"
        + "    def other(self, allowed):\n        semilocal_force = allowed\n"
    )
    with pytest.raises(RuntimeError, match="capability owner is ambiguous"):
        force_admission_owner(source)


def test_discovery_follows_multiple_levels_without_looping() -> None:
    source = """class Calculator:
    def __init__(self):
        self.forward()
    def forward(self):
        self.admit()
    def admit(self):
        semilocal_force = True
        self.forward()
"""
    assert force_admission_owner(source) is not None
