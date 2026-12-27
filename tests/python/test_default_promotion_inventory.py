"""Regression coverage for the #1598 default-promotion inventory."""

from __future__ import annotations

import copy
import json
import shutil
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from tools._compiler_source import resolve_compiler_source
from tools.check_default_promotion_inventory import (
    DEFAULT_INVENTORY,
    ROOT,
    expand_inventory_shards,
    load_and_validate,
    validate_inventory,
)
from tools.generativeqc_validation.cuda_aot_policy import check_defaults


def _payload() -> dict:
    payload, errors = load_and_validate(DEFAULT_INVENTORY, root=ROOT)
    assert not errors
    return payload


def _copy_audited_sources(payload: dict, destination_root: Path) -> None:
    sources = set(payload["scope"]["audited_sources"])
    for entry in payload["entries"]:
        sources.update(entry["sources"])
    for relative in sorted(sources):
        source = resolve_compiler_source(ROOT, relative)
        destination = destination_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def _check_aot_decisions(root: Path) -> None:
    """Use the semantic AOT gate rather than duplicate its retained defaults."""
    inventory = json.loads(
        (ROOT / "manifests/maintenance/cuda_aot_default_decisions.json").read_text()
    )
    for field in ("manifest", "effective_policies"):
        relative = inventory["retained_baseline"][field]
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    check_defaults(root, inventory, source_identity="0" * 64)


def test_current_default_promotion_inventory_is_complete() -> None:
    payload, errors = load_and_validate(DEFAULT_INVENTORY, root=ROOT)
    assert not errors
    assert payload["tracking_issue"] == 1598
    assert len(payload["entries"]) >= 10


def test_shared_force_grid_control_requires_registration() -> None:
    """A device-work policy cannot become an unowned performance default."""
    payload = _payload()
    control = "dft-policy:GENERATIVEQC_STATIONARY_SHARED_GRID"
    payload["entries"] = [
        entry for entry in payload["entries"] if control not in entry["controls"]
    ]
    assert any(
        "unregistered audited controls" in error and control in error
        for error in validate_inventory(payload, root=ROOT)
    )


def test_native_force_dense_ablation_requires_diagnostic_registration() -> None:
    """The same-binary opt-out must retain an owner, not imply map promotion."""
    payload = _payload()
    control = "dft-policy:GENERATIVEQC_CUDA_FORCE_ACTIVE_AO"
    entry = next(entry for entry in payload["entries"] if control in entry["controls"])
    assert entry["classification"] == "diagnostic-test-only"
    payload["entries"].remove(entry)
    assert any(
        "unregistered audited controls" in error and control in error
        for error in validate_inventory(payload, root=ROOT)
    )


@pytest.mark.parametrize("suffix", ["SOURCE", "BUILD"])
def test_combined_range_source_requires_registration(suffix: str) -> None:
    """The coefficient-bound K and producer defaults retain rollback owners."""
    payload = _payload()
    control = f"ks-runtime:GENERATIVEQC_KS_COMBINED_RANGE_{suffix}"
    entry = next(entry for entry in payload["entries"] if control in entry["controls"])
    assert entry["classification"] == "already-default"
    payload["entries"] = [
        entry for entry in payload["entries"] if control not in entry["controls"]
    ]
    assert any(
        "unregistered audited controls" in error and control in error
        for error in validate_inventory(payload, root=ROOT)
    )


def test_occupied_xc_inventory_tracks_automatic_admission() -> None:
    """The public default must not remain documented as an opt-in experiment."""
    entry = next(
        entry
        for entry in _payload()["entries"]
        if entry["id"] == "ks.occupied-xc-density-features"
    )
    assert entry["classification"] == "already-default"
    assert "tests/python/test_ks_occupied_xc_policy.py" in entry["evidence"]


def test_deferred_range_anchor_inventory_tracks_guarded_default() -> None:
    """Fitted and Direct default evidence must not remain an opt-in proposal."""
    entry = next(
        entry
        for entry in _payload()["entries"]
        if entry["id"] == "scf.deferred-range-warm-anchor"
    )
    assert entry["classification"] == "already-default"
    assert {
        "tests/python/test_lazy_range_warm_anchor_cuda.py",
        "tests/python/test_direct_range_warm_anchor_cuda.py",
        "tests/python/test_lazy_range_force_headroom.py",
    } <= set(entry["evidence"])


@pytest.mark.parametrize(
    "control",
    [
        "ks-runtime:GENERATIVEQC_CUDA_KS_WARM_FACTOR",
        "ks-runtime:GENERATIVEQC_CUDA_KS_WARM_FACTOR_AUDIT",
        "ks-runtime:GENERATIVEQC_CUDA_KS_OCCUPIED_XC",
    ],
)
def test_warm_factor_controls_require_inventory_registration(control: str) -> None:
    """Production selection and diagnostic overhead need separate policy owners."""
    payload = _payload()
    payload["entries"] = [
        entry for entry in payload["entries"] if control not in entry["controls"]
    ]
    assert any(
        "unregistered audited controls" in error and control in error
        for error in validate_inventory(payload, root=ROOT)
    )


def test_partial_source_default_requires_new_qualification(tmp_path: Path) -> None:
    """A measured explicit mask cannot silently become the production default."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/cuda/direct_jk_source_policy.hpp"
    original = source.read_text()
    source.write_text(original.replace("mask{(1U << 28) - 1}", "mask{32752}"))
    assert any(
        "experimental partial source default or admission drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "relative,before,after",
    [
        (
            "src/cc/df_triples_cuda.cu",
            "p.panel_capacity == 3 && execution_plan.pair_pointer_bytes()",
            "p.panel_capacity >= 2 && execution_plan.pair_pointer_bytes()",
        ),
        (
            "src/cc/df_triples_cuda.cu",
            "if (paired.total <= max_bytes) p = paired;",
            "p = paired;",
        ),
        (
            "src/cc/df_triples_cuda.cu",
            "std::array<std::size_t, 6> seed_permutations{};",
            "std::array<std::size_t, 2> seed_permutations{};",
        ),
        (
            "tools/generate_df_occupied_triples.py",
            "return precision.arithmetic.is_strict_fp64() &&",
            "return true &&",
        ),
        (
            "tools/generate_df_occupied_triples.py",
            "second_output!=first_output+v3",
            "second_output==nullptr",
        ),
    ],
)
def test_independent_pair_default_refuses_domain_or_capacity_drift(
    tmp_path: Path, relative: str, before: str, after: str
) -> None:
    """Pair admission cannot widen or silently lose complete fallback groups."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / relative
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "independent-pair admission drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "relative,before,after",
    [
        ("src/scf/cuda/direct_jk_source_policy.hpp", "if (!cold_phase)", "if (false)"),
        (
            "src/scf/cuda/direct_jk_source_policy.hpp",
            "maximum_angular != 3",
            "maximum_angular > 3",
        ),
        (
            "src/scf/cuda/direct_jk_source_policy.hpp",
            "maximum_iterations < 8",
            "maximum_iterations < 4",
        ),
        (
            "src/scf/cuda/direct_jk_source_lease.hpp",
            "value_ceiling = 8ULL << 30",
            "value_ceiling = 16ULL << 30",
        ),
        (
            "src/scf/cuda/direct_jk_source_lease.cpp",
            "device_overhead, 256ULL << 20",
            "device_overhead, 0",
        ),
    ],
)
def test_rhf_phase_value_default_domain_is_audited(
    tmp_path: Path, relative: str, before: str, after: str
) -> None:
    """Widening automatic construction needs renewed endpoint qualification."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / relative
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "RHF phase-value auto default or admission domain drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


def test_df_rhf_guess_rollback_selector_is_discovered(tmp_path: Path) -> None:
    """Register the public rollback; executable policy tests protect admission."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/methods/df_hf_guess.cpp"
    original = source.read_text()
    source.write_text(
        original.replace("GENERATIVEQC_DF_CCSDT_REFERENCE_GUESS", "REMOVED_SELECTOR")
    )
    assert any(
        "DF-RHF preconvergence rollback selector drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "control",
    [
        "GENERATIVEQC_CUDA_XC_BATCH_TILES",
        "GENERATIVEQC_CUDA_XC_BATCH_BYTES",
        "GENERATIVEQC_CUDA_XC_COMPACT_BATCH",
        "GENERATIVEQC_CUDA_XC_RAGGED_BATCH",
    ],
)
def test_native_xc_batch_rollback_selectors_are_audited(
    tmp_path: Path, control: str
) -> None:
    """Retain opt-outs without pinning the spelling of the compiled policy."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/dft/cuda_ks.cpp"
    original = source.read_text()
    assert control in original
    source.write_text(original.replace(control, "REMOVED_SELECTOR"))
    assert any(
        "XC point-batch rollback selector missing" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "relative,before,after",
    [
        ("src/dft/cuda_ks_final_validation_policy.hpp", "aos >= 384", "aos >= 17"),
        ("src/dft/cuda_ks_final_validation_policy.hpp", "spins == 1", "spins <= 2"),
        (
            "src/dft/cuda_ks_final_validation_policy.hpp",
            "if (!setting) return default_eligible;",
            "if (!setting) return true;",
        ),
        (
            "src/dft/cuda_ks_final_validation_policy.hpp",
            "std::isfinite(coefficient)",
            "true",
        ),
        (
            "src/dft/cuda_ks_final_validation_policy.hpp",
            "coefficient < 0.0",
            "coefficient <= 0.0",
        ),
        (
            "src/dft/cuda_ks_final_validation_policy.hpp",
            "coefficient >= -0.5",
            "coefficient >= -1.0",
        ),
        (
            "src/dft/cuda_ks.cpp",
            "final_validation_partial && matrix_products.library_enabled()",
            "matrix_products.library_enabled()",
        ),
        (
            "src/dft/cuda_ks.cpp",
            "final_validation_partial && matrix_products.library_enabled()",
            "final_validation_partial",
        ),
        (
            "src/dft/cuda_ks.cpp",
            "!final_stationary_weights_ready;",
            "true;",
        ),
    ],
)
def test_native_ks_final_validation_default_is_audited(
    tmp_path: Path, relative: str, before: str, after: str
) -> None:
    """Audit exact-hybrid bounds and required matrix resources and live leases."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / relative
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "KS final-validation default" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "relative,before,after",
    [
        ("src/dft/cuda_spd_force_policy.hpp", "aos >= 384", "aos >= 17"),
        ("src/dft/cuda_spd_force_policy.hpp", "spins == 1", "spins <= 2"),
        (
            "src/scf/cuda/direct_spd_force_schedule.hpp",
            "if (selector.empty()) return DirectSpdForceSchedule::Automatic;",
            "if (selector.empty()) return DirectSpdForceSchedule::SpatialReuse;",
        ),
        (
            "src/scf/cuda/direct_spd_force_schedule.hpp",
            "return qualified_default ? DirectSpdForceSchedule::DensityReuse",
            "return true ? DirectSpdForceSchedule::DensityReuse",
        ),
        (
            "src/methods/dft_method.cpp",
            "!execution_plan_.d4_correction",
            "true",
        ),
        (
            "src/methods/dft_method.cpp",
            # Arithmetic is covered by the compiled force-consumer policy test;
            # the inventory continues to reject widened model admission.
            "system_.ecp_terms.empty()",
            "true",
        ),
    ],
)
def test_spatial_force_default_is_audited(
    tmp_path: Path, relative: str, before: str, after: str
) -> None:
    """Widening automatic method admission requires a new scoped decision."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / relative
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "Spatial force default" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "before,after",
    [
        (
            "result.w_contraction_storage_bits == 64",
            "result.w_contraction_storage_bits == 32",
        ),
        ("result.w_contraction_compute_bits == 64", "true"),
        ("result.w_contraction_accumulation_bits == 64", "true"),
        ("distinct_moments && (i == j || j == k)", "i == j || j == k"),
        ("sources.index[permutation] != permutation", "false"),
        (
            "generated_df::energy_distinct_tile(o, v, i, j, k",
            "generated_df::energy_tile(o, v, i, j, k",
        ),
    ],
)
def test_distinct_triples_default_refuses_precision_or_routing_drift(
    tmp_path: Path, before: str, after: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/cc/df_triples_cuda.cu"
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "distinct-moment FP64 energy admission drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "before,after",
    [
        ("distinct_moments && p.panel_capacity == 3", "p.panel_capacity == 3"),
        ("distinct_moments && p.panel_capacity == 3", "distinct_moments"),
        ("energies + canonical_tile", "energies + tile"),
    ],
)
def test_panel_traversal_refuses_domain_or_reduction_order_drift(
    tmp_path: Path, before: str, after: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/cc/df_triples_cuda.cu"
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "bounded panel traversal admission drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "before,after",
    [
        ("d.w_contraction_storage_bits == 64", "true"),
        ("d.w_contraction_compute_bits == 64", "true"),
        ("d.w_contraction_accumulation_bits == 64", "true"),
        ("const auto source = sources.index[perm];", "const auto source = perm;"),
        (
            "moments + perm * p.v3, moments + source * p.v3",
            "bar_w + perm * p.v3, moments + source * p.v3",
        ),
        (
            "bar_w + perm * p.v3, bar_panel, out, reverse_gemm",
            "bar_w, bar_panel, out, reverse_gemm",
        ),
    ],
)
def test_force_distinct_default_refuses_precision_copy_or_cotangent_drift(
    tmp_path: Path, before: str, after: str
) -> None:
    """Forward reuse must never broaden precision or collapse reverse slots."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/cc/df_triples_cuda.cu"
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "forward-only force admission drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


def test_fixture_copies_registered_sources_outside_the_audited_scope(
    tmp_path: Path,
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    for entry in payload["entries"]:
        for relative in entry["sources"]:
            assert (tmp_path / relative).read_bytes() == resolve_compiler_source(
                ROOT, relative
            ).read_bytes()
    assert not validate_inventory(payload, root=tmp_path)


@pytest.mark.parametrize(
    "profile,value", (("portable_cuda", True), ("sm_120", False), ("sm_120", 1))
)
def test_rys_task_default_preference_requires_an_audited_decision(
    tmp_path: Path, profile: str, value: object
) -> None:
    """A label cannot broaden the retained stock default policy."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = (
        tmp_path / "python/generativeqc_compiler/integral/production_shell_classes.json"
    )
    manifest = json.loads(source.read_text())
    manifest["architectures"][profile]["prefer_rys_task_fock"] = value
    source.write_text(json.dumps(manifest))
    if profile == "portable_cuda" and value is True:
        # No optional modules means no effective preferred route. An inert
        # flag is not a global default change or scientific qualification.
        _check_aot_decisions(tmp_path)
        return
    with pytest.raises((ValueError, TypeError)):
        _check_aot_decisions(tmp_path)


@pytest.mark.parametrize(
    "mutation",
    ("class", "target", "duplicate", "invalid", "empty", "absent", "empty_target"),
)
def test_rys_task_manifest_preferences_require_renewed_qualification(
    tmp_path: Path, mutation: str
) -> None:
    """Moving admission to manifest data preserves the measured-domain ratchet."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = (
        tmp_path / "python/generativeqc_compiler/integral/production_shell_classes.json"
    )
    manifest = json.loads(source.read_text())
    profiles = manifest["architectures"]
    from generativeqc_compiler.integral.production_contracts import (
        RYS_TASK_FOCK_CLASS_SETS,
    )

    classes = list(RYS_TASK_FOCK_CLASS_SETS["bounded_spd"])
    profiles["sm_120"]["preferred_rys_task_fock_shell_classes"] = classes
    if mutation == "class":
        classes.append("ssss")
    elif mutation == "target":
        profiles["sm_90"] = copy.deepcopy(profiles["sm_120"])
    elif mutation == "duplicate":
        classes.append(classes[0])
    elif mutation == "empty":
        classes.clear()
    elif mutation == "absent":
        del profiles["sm_120"]["preferred_rys_task_fock_shell_classes"]
    elif mutation == "empty_target":
        profiles["sm_90"] = copy.deepcopy(profiles["sm_120"])
        profiles["sm_90"]["preferred_rys_task_fock_shell_classes"] = []
    else:
        classes.append(None)
    source.write_text(json.dumps(manifest))
    if mutation == "absent":
        # The shared preference set equals the former explicit override.
        _check_aot_decisions(tmp_path)
        return
    with pytest.raises((ValueError, TypeError)):
        _check_aot_decisions(tmp_path)


@pytest.mark.parametrize(
    "before,after",
    [
        (
            "return exchange ? DirectFockLowering::Default : DirectFockLowering::Incumbent;",
            "return exchange ? DirectFockLowering::RysTask : DirectFockLowering::Incumbent;",
        ),
        (
            "selection.rys_task_fock_mask &= class_mask;",
            "selection.rys_task_fock_mask |= class_mask;",
        ),
        (
            "selection.rys_task_fock_mask = generated::preferred_rys_task_fock_shell_class_mask();",
            "selection.rys_task_fock_mask = generated::enabled_rys_task_fock_shell_class_mask();",
        ),
    ],
)
def test_unified_k_selector_cannot_bypass_preference_or_coverage(
    tmp_path: Path, before: str, after: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/cuda/direct_fock_lowering.hpp"
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "Rys-task default selection/filter guard drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


def test_work_default_must_be_audited_independently_of_task_preference(
    tmp_path: Path,
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/cuda/direct_fock_lowering.hpp"
    original = source.read_text()
    source.write_text(
        original.replace(
            "return detail::GeneratedExchangeTaskSchedule::Work;",
            "return detail::GeneratedExchangeTaskSchedule::Fill;",
            1,
        )
    )
    assert any(
        "Direct K work schedule default/selection guard drifted" in error
        for error in validate_inventory(payload, root=tmp_path)
    )


def test_inventory_requires_owner_rationale_and_revisit_condition() -> None:
    payload = _payload()
    for field, value in (
        ("owner_issues", []),
        ("rationale", ""),
        ("revisit_condition", ""),
    ):
        candidate = copy.deepcopy(payload)
        candidate["entries"][0][field] = value
        errors = validate_inventory(candidate, root=ROOT, check_sources=False)
        assert any(field in error for error in errors)


def test_inventory_rejects_duplicate_control_registration() -> None:
    payload = _payload()
    candidate = copy.deepcopy(payload)
    control = candidate["entries"][0]["controls"][0]
    candidate["entries"][1]["controls"].append(control)
    errors = validate_inventory(candidate, root=ROOT, check_sources=False)
    assert any("registered by both" in error for error in errors)


def test_unqualified_research_requires_a_specific_followup_owner() -> None:
    """A completed policy tracker must not become the sole research backlog."""
    payload = _payload()
    entry = next(
        item
        for item in payload["entries"]
        if item["classification"] == "needs-qualification"
    )
    entry["owner_issues"] = [1598]
    assert any(
        "requires a narrower owner" in error
        for error in validate_inventory(payload, root=ROOT, check_sources=False)
    )
    entry["owner_issues"] = [1598, 597]
    assert not validate_inventory(payload, root=ROOT, check_sources=False)


def test_inventory_rejects_missing_audited_control() -> None:
    payload = _payload()
    candidate = copy.deepcopy(payload)
    target = "tensor-execution:cuda-graph"
    for entry in candidate["entries"]:
        if target in entry["controls"]:
            entry["controls"].remove(target)
            break
    errors = validate_inventory(candidate, root=ROOT)
    assert any(target in error and "unregistered" in error for error in errors)


def test_new_tensor_schedule_opt_in_must_be_registered(tmp_path: Path) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)

    plan = tmp_path / "python/generativeqc_compiler/tensor/cuda_plan.py"
    source = plan.read_text()
    source = source.replace(
        "    direct_gemm: bool = True\n",
        "    new_default_off_path: bool = False\n    direct_gemm: bool = True\n",
        1,
    )
    assert "new_default_off_path" in source
    plan.write_text(source)

    errors = validate_inventory(payload, root=tmp_path)
    assert any(
        "tensor-schedule:new_default_off_path" in error and "unregistered" in error
        for error in errors
    )


@pytest.mark.parametrize("prefix", ["experimental_", "incremental_"])
@pytest.mark.parametrize(
    "initializer", ["{}", "{false}", " = false", "{true}", " = true", " = policy()", ""]
)
def test_new_scf_control_must_be_registered_independently_of_initializer(
    tmp_path: Path, prefix: str, initializer: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    name = f"{prefix}new_path"
    source = tmp_path / "src/scf/types.hpp"
    original = source.read_text()
    changed = original.replace(
        "struct ScfOptions {", f"struct ScfOptions {{\n  bool {name}{initializer};", 1
    )
    assert changed != original
    source.write_text(changed)

    errors = validate_inventory(payload, root=tmp_path)
    assert any(
        f"scf-option:{name}" in error and "unregistered" in error for error in errors
    )


def test_commented_scf_declarations_are_not_controls(tmp_path: Path) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/types.hpp"
    source.write_text(
        source.read_text()
        + "\n// bool experimental_removed_path{false};\n"
        + "/* bool incremental_removed_path = false; */\n"
    )
    assert not validate_inventory(payload, root=tmp_path)


def test_scf_comment_separates_type_and_control_name(tmp_path: Path) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/types.hpp"
    source.write_text(
        source.read_text().replace(
            "struct ScfOptions {",
            "struct ScfOptions {\n  bool/* explanation */experimental_new_path{false};",
            1,
        )
    )
    errors = validate_inventory(payload, root=tmp_path)
    assert any("scf-option:experimental_new_path" in error for error in errors)


@pytest.mark.parametrize("initializer", ["{false}", " = false", " = policy()"])
def test_registered_scf_control_survives_initializer_changes(
    tmp_path: Path, initializer: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/types.hpp"
    source.write_text(
        source.read_text().replace(
            "bool incremental_direct_jk{};",
            f"bool incremental_direct_jk{initializer};",
            1,
        )
    )
    assert not validate_inventory(payload, root=tmp_path)


def test_tensor_schedule_classifications_preserve_existing_decisions() -> None:
    entries = {
        control: entry
        for entry in _payload()["entries"]
        for control in entry["controls"]
    }
    for name in ("stream_reductions", "streamed_gemm_reduction"):
        entry = entries[f"tensor-schedule:{name}"]
        assert entry["classification"] == "negative-evidence"
        assert any("generated-reduction-h100" in item for item in entry["evidence"])
    assert entries["tensor-schedule:direct_gemm"]["classification"] == "already-default"
    assert entries["tensor-schedule:layouts"]["classification"] == "retained-opt-in"


def test_policy_taxonomy_declares_scientific_choices() -> None:
    payload = _payload()
    assert "scientific-choice" in payload["classifications"]
    candidate = copy.deepcopy(payload)
    candidate["classifications"].remove("scientific-choice")
    errors = validate_inventory(candidate, root=ROOT, check_sources=False)
    assert any("policy taxonomy" in error for error in errors)


def test_scientific_model_and_projection_choices_remain_explicit() -> None:
    entries = {
        control: entry
        for entry in _payload()["entries"]
        for control in entry["controls"]
    }
    for control in (
        "public-model:density-fitting",
        "public-model:cosx-exchange",
        "initial-guess:basis-projection",
    ):
        assert entries[control]["classification"] == "scientific-choice"
    assert (
        entries["initial-guess:preliminary-scf"]["classification"]
        == "needs-qualification"
    )
    assert (
        entries["cc-option:packed_diis"]["classification"]
        == "guarded-promotion-candidate"
    )


def test_cc_batched_replay_registration_records_scoped_automatic_use() -> None:
    """One-slice internal initialization must not hide the CUDA energy owner."""
    entry = next(
        item
        for item in _payload()["entries"]
        if "cc-option:df_replay_auxiliary_batch" in item["controls"]
    )
    assert entry["classification"] == "already-default"
    assert {
        "src/cc/solver.hpp",
        "src/cc/cuda_solver.cu",
        "src/methods/rccsd_method.cpp",
        "tools/generate_df_ccsd_native.py",
    } <= set(entry["sources"])
    assert "tests/python/test_df_cc_batched_replay.py" in entry["evidence"]
    assert (
        "benchmarks/results/df-cc-batched-replay-20261010/publication.json"
        in entry["evidence"]
    )


def test_cc_input_residual_registration_records_scoped_automatic_use() -> None:
    """An internal false initializer must not hide the qualified automatic owner."""
    entry = next(
        item
        for item in _payload()["entries"]
        if "cc-option:diis_input_residual" in item["controls"]
    )
    assert entry["classification"] == "already-default"
    assert {
        "src/cc/solver.hpp",
        "src/cc/solver.cpp",
        "src/cc/cuda_solver.cu",
        "src/methods/rccsd_method.cpp",
        "src/methods/df_ccsdt_force.cu",
    } <= set(entry["sources"])
    assert (
        "benchmarks/results/df-cc-input-residual-20261010/publication.json"
        in entry["evidence"]
    )


def test_public_density_fitting_default_is_audited(tmp_path: Path) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "python/generativeqc/calculator.py"
    changed = source.read_text().replace(
        'density_fitting: str | bool = "none"',
        'density_fitting: str | bool = "auto"',
        1,
    )
    source.write_text(changed)
    errors = validate_inventory(payload, root=tmp_path)
    assert any("density-fitting default drifted" in error for error in errors)


@pytest.mark.parametrize("approximation", ["DensityFitted", "SeminumericalCosx"])
@pytest.mark.parametrize("commented_exact", ["", "//", "/*"])
def test_fock_approximation_default_is_audited(
    tmp_path: Path, approximation: str, commented_exact: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/scf/fock_build.hpp"
    original = source.read_text()
    exact = "FockApproximation approximation{FockApproximation::Exact};"
    replacement = (
        f"FockApproximation approximation{{FockApproximation::{approximation}}};"
    )
    if commented_exact:
        suffix = " */" if commented_exact == "/*" else ""
        replacement += f"\n  {commented_exact} {exact}{suffix}"
    changed = original.replace(exact, replacement, 1)
    assert changed != original
    # The provider domain retains an independent Exact default. Neither it nor
    # comments inside FockTermSpec may hide a changed mathematical request.
    assert exact in changed
    source.write_text(changed)
    errors = validate_inventory(payload, root=tmp_path)
    assert any("Fock approximation default drifted" in error for error in errors)


def test_preliminary_initial_guess_default_is_audited(tmp_path: Path) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "python/generativeqc/calculator.py"
    changed = source.read_text().replace(
        'initial_guess: InitialGuessSpec | typing.Literal["auto"] | None = "auto"',
        'initial_guess: InitialGuessSpec | typing.Literal["auto"] | None = None',
        1,
    )
    source.write_text(changed)
    errors = validate_inventory(payload, root=tmp_path)
    assert any("initial-guess default drifted" in error for error in errors)


@pytest.mark.parametrize("initializer", ["{}", "{false}", " = false"])
@pytest.mark.parametrize(
    "relative,structure,control",
    [
        ("src/cc/solver.hpp", "SolverOptions", "cc-option:new_default_off_path"),
        (
            "src/cc/lambda_response.hpp",
            "LambdaOptions",
            "cc-option:lambda.new_default_off_path",
        ),
    ],
)
def test_new_cc_default_off_option_must_be_registered(
    tmp_path: Path, initializer: str, relative: str, structure: str, control: str
) -> None:
    """New primal and response controls must not bypass policy registration."""
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / relative
    original = source.read_text()
    changed = original.replace(
        f"struct {structure} {{",
        f"struct {structure} {{\n  bool new_default_off_path{initializer};",
        1,
    )
    assert changed != original
    source.write_text(changed)
    errors = validate_inventory(payload, root=tmp_path)
    assert any(control in error and "unregistered" in error for error in errors)


@pytest.mark.parametrize(
    "initializer", ["{}", "{false}", " = false", "{true}", " = true"]
)
def test_new_response_option_must_be_registered(
    tmp_path: Path, initializer: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / "src/hf/rhf_frame_response.hpp"
    original = source.read_text()
    changed = original.replace(
        "struct RHFFrameResponseOptions {",
        f"struct RHFFrameResponseOptions {{\n  bool new_response_path{initializer};",
        1,
    )
    assert changed != original
    source.write_text(changed)
    errors = validate_inventory(payload, root=tmp_path)
    assert any(
        "response-option:new_response_path" in error and "unregistered" in error
        for error in errors
    )


@pytest.mark.parametrize(
    "relative,before,after",
    [
        (
            "src/scf/cuda/direct_jk.cpp",
            'std::getenv("GENERATIVEQC_MD_J_ENGINE")',
            "nullptr",
        ),
        (
            "src/scf/cuda/direct_jk.cpp",
            'std::getenv("GENERATIVEQC_MD_J_ENGINE")',
            'std::getenv("GENERATIVEQC_MD_J_ENGINE_RENAMED")',
        ),
        (
            "src/scf/cuda/direct_jk.cpp",
            'std::getenv("GENERATIVEQC_DISABLE_MD_J")',
            'std::getenv("GENERATIVEQC_DISABLE_MD_J_RENAMED")',
        ),
    ],
)
def test_md_j_diagnostic_controls_remain_registered(
    tmp_path: Path, relative: str, before: str, after: str
) -> None:
    payload = _payload()
    _copy_audited_sources(payload, tmp_path)
    source = tmp_path / relative
    original = source.read_text()
    assert before in original
    source.write_text(original.replace(before, after))
    assert any(
        "MD-J default" in error for error in validate_inventory(payload, root=tmp_path)
    )


@pytest.mark.parametrize(
    "expression,controls",
    [
        (
            'std::getenv("GENERATIVEQC_KS_RESIDENT_VALUES")',
            {"GENERATIVEQC_KS_RESIDENT_VALUES"},
        ),
        (
            (
                'std::getenv(range ? "GENERATIVEQC_KS_RANGE_RESIDENT_VALUES" : '
                '"GENERATIVEQC_KS_RESIDENT_VALUES")'
            ),
            {
                "GENERATIVEQC_KS_RESIDENT_VALUES",
                "GENERATIVEQC_KS_RANGE_RESIDENT_VALUES",
            },
        ),
        (
            'policy_value("GENERATIVEQC_KS_RANGE_RESIDENT_REPLAY")',
            {"GENERATIVEQC_KS_RANGE_RESIDENT_REPLAY"},
        ),
        (
            '// "GENERATIVEQC_KS_RANGE_RESIDENT_VALUES"\n/* "GENERATIVEQC_KS_RESIDENT_VALUES" */',
            set(),
        ),
    ],
)
def test_phase_value_inventory_tracks_control_names_across_call_forms(
    tmp_path: Path, expression: str, controls: set[str]
) -> None:
    """Call-site refactors retain ownership; comments do not declare controls."""
    from tools.check_default_promotion_inventory import _discover_ks_phase_values

    source = tmp_path / "src/dft/cuda_ks.cpp"
    source.parent.mkdir(parents=True)
    source.write_text(expression)
    assert set(_discover_ks_phase_values(tmp_path)) == {
        f"ks-runtime:{name}" for name in controls
    }


def test_current_policy_shards_have_unique_file_owned_ids() -> None:
    root = json.loads(DEFAULT_INVENTORY.read_text())
    assert root["schema_version"] == 2
    assert "entries" not in root
    assembled, errors = expand_inventory_shards(root, root=ROOT)
    assert not errors
    assert assembled["schema_version"] == 1
    assert len(assembled["entries"]) >= 83
    assert len({entry["id"] for entry in assembled["entries"]}) == len(
        assembled["entries"]
    )


@pytest.mark.parametrize("damage", ["absent", "wrong-id", "invalid", "nested"])
def test_policy_shards_fail_closed_before_control_validation(
    tmp_path: Path, damage: str
) -> None:
    directory = tmp_path / "manifests/maintenance/default_promotion"
    directory.mkdir(parents=True)
    shard = directory / "ks.test.json"
    shard.write_text(json.dumps({"id": "ks.test", "controls": ["ks-runtime:test"]}))
    index = {
        "schema": "generativeqc.default-promotion-inventory",
        "schema_version": 2,
        "entries_dir": "manifests/maintenance/default_promotion",
    }
    if damage == "absent":
        shard.unlink()
    elif damage == "wrong-id":
        shard.write_text(json.dumps({"id": "different"}))
    elif damage == "invalid":
        shard.write_text("{bad-json")
    elif damage == "nested":
        (directory / "unexpected").mkdir()
    _, errors = expand_inventory_shards(index, root=tmp_path)
    assert errors


def test_policy_shard_rejects_escape_directory(tmp_path: Path) -> None:
    root = {
        "schema": "generativeqc.default-promotion-inventory",
        "schema_version": 2,
        "entries_dir": "manifests/maintenance/../../outside",
    }
    _, errors = expand_inventory_shards(root, root=tmp_path)
    assert errors
